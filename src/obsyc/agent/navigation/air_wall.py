"""运行时动态空气墙识别、侧向探墙区分与会话级动态禁行封边。

为什么独立于静态缓存存在：
本地 BTID / NVDB 缓存不含「剧情/扩建未开放空气墙」标记字段。静态层仅能拦截
RiverBank 围合内陆水体与低覆盖崖唇；当未开放边界直接横在纯平地高覆盖区域时，
必须由运行时结合四条证据（推键停滞 + 画面未亮跳跃键 + 缓存平地排他 + 侧向探墙
切向可动但法向仍被同线挡住）区分「点状障碍」与「线性空气墙」，并在会话内动态
写入禁行边界、抑制盲跳、在目标无通路时干净中止。
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from .game_cache import WorldGrid
from .terrain_cost import TERRAIN_FLAT
from .weighted_grid import WeightedTraversableGrid

Point2D = tuple[float, float]


class BarrierKind(str, Enum):
    """运行时停滞接触面语义分类。"""

    NONE = "none"
    KNOWN_TERRAIN = "known_terrain"
    POINT_OBSTACLE = "point_obstacle"
    SUSPECTED_AIR_WALL = "suspected_air_wall"
    CONFIRMED_AIR_WALL = "confirmed_air_wall"


def _normalize_2d(vx: float, vz: float) -> Point2D | None:
    norm = math.hypot(float(vx), float(vz))
    if norm <= 1e-6 or not math.isfinite(norm):
        return None
    return (float(vx) / norm, float(vz) / norm)


@dataclass(frozen=True, slots=True)
class DynamicBarrierSegment:
    """连续世界米制 `(x, z)` 空间中的有向矩形禁行切片。

    - `normal_xz` 指向阻挡面内部（单位向量）；
    - `tangent_xz` 沿阻挡面切线方向（单位向量 `(-nz, nx)`）；
    - 点状/疑似障碍取窄半宽（约 `0.65 m`），确证线性空气墙沿切向延展（`>= 1.9 m`）。
    """

    center_xz: Point2D
    normal_xz: Point2D
    tangent_xz: Point2D
    half_width_m: float
    thickness_m: float = 0.60
    kind: BarrierKind = BarrierKind.SUSPECTED_AIR_WALL
    hits: int = 1

    def _to_local(self, x: float, z: float) -> tuple[float, float]:
        dx = float(x) - self.center_xz[0]
        dz = float(z) - self.center_xz[1]
        dn = dx * self.normal_xz[0] + dz * self.normal_xz[1]
        dt = dx * self.tangent_xz[0] + dz * self.tangent_xz[1]
        return (dn, dt)

    def contains_point(self, x: float, z: float, *, margin_m: float = 0.0) -> bool:
        """判断世界点 `(x, z)` 是否落入该动态禁行切片（含可选外扩安全余量）。"""
        dn, dt = self._to_local(x, z)
        m = max(0.0, float(margin_m))
        return abs(dn) <= (self.thickness_m * 0.5 + m) and abs(dt) <= (self.half_width_m + m)

    def intersects_segment(
        self,
        a_xz: Point2D,
        b_xz: Point2D,
        *,
        margin_m: float = 0.0,
    ) -> bool:
        """在局部 `(dn, dt)` 坐标系内用精确 Liang-Barsky 线段-矩形相交检测拦截穿墙门户。"""
        an, at = self._to_local(a_xz[0], a_xz[1])
        bn, bt = self._to_local(b_xz[0], b_xz[1])
        m = max(0.0, float(margin_m))
        hn = self.thickness_m * 0.5 + m
        ht = self.half_width_m + m

        dn = bn - an
        dt = bt - at
        t0, t1 = 0.0, 1.0
        for p, q in (
            (-dn, an + hn),
            (dn, hn - an),
            (-dt, at + ht),
            (dt, ht - at),
        ):
            if abs(p) <= 1e-12:
                if q < 0.0:
                    return False
                continue
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
        return t0 <= t1


@dataclass(frozen=True, slots=True)
class AirWallAssessment:
    """单次停滞或侧向探墙后的空气墙判定结论。"""

    kind: BarrierKind
    suppress_jump: bool
    barrier: DynamicBarrierSegment | None
    suggested_probe_bearings_deg: tuple[float, ...]
    same_wall_hits: int
    should_abort_unreachable: bool
    reason: str


class DynamicAirWallTracker:
    """会话级动态空气墙识别器与禁行边界表。"""

    def __init__(
        self,
        *,
        min_stall_hold_s: float = 0.70,
        max_stall_disp_m: float = 0.22,
        flat_height_tol_m: float = 0.22,
        flat_min_coverage: float = 0.75,
        same_line_normal_cos: float = 0.78,
        same_line_normal_tol_m: float = 0.60,
        min_lateral_sep_m: float = 0.55,
        max_lateral_span_m: float = 6.5,
        point_half_width_m: float = 0.65,
        air_wall_half_width_m: float = 1.90,
        barrier_forward_offset_m: float = 0.45,
        max_confirmed_rehits: int = 2,
    ) -> None:
        self.min_stall_hold_s = max(0.1, float(min_stall_hold_s))
        self.max_stall_disp_m = max(0.02, float(max_stall_disp_m))
        self.flat_height_tol_m = max(0.05, float(flat_height_tol_m))
        self.flat_min_coverage = max(0.0, min(1.0, float(flat_min_coverage)))
        self.same_line_normal_cos = max(0.3, min(0.99, float(same_line_normal_cos)))
        self.same_line_normal_tol_m = max(0.15, float(same_line_normal_tol_m))
        self.min_lateral_sep_m = max(0.20, float(min_lateral_sep_m))
        self.max_lateral_span_m = max(1.0, float(max_lateral_span_m))
        self.point_half_width_m = max(0.25, float(point_half_width_m))
        self.air_wall_half_width_m = max(self.point_half_width_m, float(air_wall_half_width_m))
        self.barrier_forward_offset_m = max(0.15, float(barrier_forward_offset_m))
        self.max_confirmed_rehits = max(1, int(max_confirmed_rehits))

        self._barriers: list[DynamicBarrierSegment] = []
        self._contacts: list[tuple[Point2D, Point2D]] = []
        self._confirmed_leg_hits: int = 0

    @property
    def barriers(self) -> tuple[DynamicBarrierSegment, ...]:
        return tuple(self._barriers)

    @property
    def confirmed_leg_hits(self) -> int:
        return int(self._confirmed_leg_hits)

    def reset_leg(self, *, clear_barriers: bool = False) -> None:
        """切换新目标时重置单段撞墙计数；默认保留本会话已学到的空气墙切片避免重复撞击。"""
        self._confirmed_leg_hits = 0
        if clear_barriers:
            self._barriers.clear()
            self._contacts.clear()

    def _find_matching_barrier_index(
        self,
        pos_xz: Point2D,
        normal_xz: Point2D,
    ) -> tuple[int, float] | None:
        """在已有动态切片中匹配同法线、同直线的边界，返回 `(index, tangential_offset_m)`。"""
        best: tuple[float, int, float] | None = None
        for idx, bar in enumerate(self._barriers):
            dot_n = bar.normal_xz[0] * normal_xz[0] + bar.normal_xz[1] * normal_xz[1]
            if dot_n < self.same_line_normal_cos:
                continue
            # 以接触点前推 barrier_forward_offset_m 与已有切片中心比对法向距离与切向距离。
            wx = pos_xz[0] + normal_xz[0] * self.barrier_forward_offset_m
            wz = pos_xz[1] + normal_xz[1] * self.barrier_forward_offset_m
            dn, dt = bar._to_local(wx, wz)
            if abs(dn) <= self.same_line_normal_tol_m and abs(dt) <= self.max_lateral_span_m:
                score = abs(dn) + 0.1 * abs(dt)
                if best is None or score < best[0]:
                    best = (score, idx, dt)
        if best is None:
            return None
        return (best[1], best[2])

    def _upsert_linear_wall(
        self,
        match_idx: int | None,
        anchor_a_xz: Point2D,
        anchor_b_xz: Point2D,
        normal_xz: Point2D,
    ) -> DynamicBarrierSegment:
        tx, tz = (-normal_xz[1], normal_xz[0])
        mid_x = 0.5 * (anchor_a_xz[0] + anchor_b_xz[0]) + normal_xz[0] * self.barrier_forward_offset_m
        mid_z = 0.5 * (anchor_a_xz[1] + anchor_b_xz[1]) + normal_xz[1] * self.barrier_forward_offset_m
        sep_t = abs((anchor_b_xz[0] - anchor_a_xz[0]) * tx + (anchor_b_xz[1] - anchor_a_xz[1]) * tz)
        new_half_w = max(self.air_wall_half_width_m, 0.5 * sep_t + 0.95)
        if match_idx is not None:
            old = self._barriers[match_idx]
            old_dn, old_dt = old._to_local(mid_x, mid_z)
            span_min = min(-old.half_width_m, old_dt - new_half_w)
            span_max = max(old.half_width_m, old_dt + new_half_w)
            shift_t = 0.5 * (span_min + span_max)
            merged_half_w = max(self.air_wall_half_width_m, 0.5 * (span_max - span_min))
            cx = old.center_xz[0] + old.tangent_xz[0] * shift_t + old.normal_xz[0] * (0.25 * old_dn)
            cz = old.center_xz[1] + old.tangent_xz[1] * shift_t + old.normal_xz[1] * (0.25 * old_dn)
            seg = DynamicBarrierSegment(
                center_xz=(round(cx, 4), round(cz, 4)),
                normal_xz=old.normal_xz,
                tangent_xz=old.tangent_xz,
                half_width_m=round(merged_half_w, 4),
                thickness_m=old.thickness_m,
                kind=BarrierKind.CONFIRMED_AIR_WALL,
                hits=old.hits + 1,
            )
            self._barriers[match_idx] = seg
            return seg
        seg = DynamicBarrierSegment(
            center_xz=(round(mid_x, 4), round(mid_z, 4)),
            normal_xz=normal_xz,
            tangent_xz=(tx, tz),
            half_width_m=round(new_half_w, 4),
            thickness_m=0.65,
            kind=BarrierKind.CONFIRMED_AIR_WALL,
            hits=2,
        )
        self._barriers.append(seg)
        return seg

    def assess_stall(
        self,
        *,
        pos_xz: Point2D,
        desired_dir_xz: Point2D,
        hold_duration_s: float,
        actual_forward_disp_m: float,
        jump_prompt_visible: bool,
        ahead_walkable: bool = True,
        ahead_height_delta_m: float | None = 0.0,
        ahead_coverage: float = 1.0,
        ahead_terrain_code: int = TERRAIN_FLAT,
    ) -> AirWallAssessment:
        """结合推键停滞、跳跃键画面状态、缓存平地排他与历史同线接触，判定是否为空气墙。"""
        if float(hold_duration_s) < self.min_stall_hold_s or float(actual_forward_disp_m) >= self.max_stall_disp_m:
            return AirWallAssessment(
                kind=BarrierKind.NONE,
                suppress_jump=False,
                barrier=None,
                suggested_probe_bearings_deg=(),
                same_wall_hits=0,
                should_abort_unreachable=False,
                reason="not_stalled",
            )

        if jump_prompt_visible:
            # 跳跃键在游戏里只在靠近真实可跳台阶/障碍沿时才亮起，绝不误判为空气墙。
            return AirWallAssessment(
                kind=BarrierKind.KNOWN_TERRAIN,
                suppress_jump=False,
                barrier=None,
                suggested_probe_bearings_deg=(),
                same_wall_hits=0,
                should_abort_unreachable=False,
                reason="jump_prompt_visible",
            )

        has_known_step = ahead_height_delta_m is not None and abs(float(ahead_height_delta_m)) >= self.flat_height_tol_m
        if (
            (not ahead_walkable)
            or int(ahead_terrain_code) != TERRAIN_FLAT
            or float(ahead_coverage) < self.flat_min_coverage
            or has_known_step
        ):
            return AirWallAssessment(
                kind=BarrierKind.KNOWN_TERRAIN,
                suppress_jump=True,
                barrier=None,
                suggested_probe_bearings_deg=(),
                same_wall_hits=0,
                should_abort_unreachable=False,
                reason="known_cache_obstacle_without_jump_prompt",
            )

        normal = _normalize_2d(desired_dir_xz[0], desired_dir_xz[1])
        if normal is None:
            return AirWallAssessment(
                kind=BarrierKind.NONE,
                suppress_jump=True,
                barrier=None,
                suggested_probe_bearings_deg=(),
                same_wall_hits=0,
                should_abort_unreachable=False,
                reason="zero_direction",
            )

        nx, nz = normal
        tx, tz = (-nz, nx)
        brg_deg = math.degrees(math.atan2(nx, nz)) % 360.0
        probe_bearings = (round((brg_deg + 55.0) % 360.0, 2), round((brg_deg - 55.0) % 360.0, 2))
        self._contacts.append(((float(pos_xz[0]), float(pos_xz[1])), normal))

        matched = self._find_matching_barrier_index(pos_xz, normal)
        if matched is not None:
            idx, dt_sep = matched
            prev = self._barriers[idx]
            if prev.kind == BarrierKind.CONFIRMED_AIR_WALL:
                # 先反减 forward offset 还原接触线锚点，避免每次重撞把中心再向前漂移一个 offset。
                prev_contact = (
                    prev.center_xz[0] - prev.normal_xz[0] * self.barrier_forward_offset_m,
                    prev.center_xz[1] - prev.normal_xz[1] * self.barrier_forward_offset_m,
                )
                seg = self._upsert_linear_wall(idx, prev_contact, pos_xz, normal)
                self._confirmed_leg_hits += 1
                return AirWallAssessment(
                    kind=BarrierKind.CONFIRMED_AIR_WALL,
                    suppress_jump=True,
                    barrier=seg,
                    suggested_probe_bearings_deg=probe_bearings,
                    same_wall_hits=seg.hits,
                    should_abort_unreachable=self._confirmed_leg_hits >= self.max_confirmed_rehits,
                    reason="repeated_confirmed_air_wall_hit",
                )
            if abs(dt_sep) >= self.min_lateral_sep_m:
                # 切向已横向移动 >= 0.55 m，但沿同一法线再次停滞于同一条直线 -> 确证线性空气墙。
                prev_contact = (
                    prev.center_xz[0] - prev.normal_xz[0] * self.barrier_forward_offset_m,
                    prev.center_xz[1] - prev.normal_xz[1] * self.barrier_forward_offset_m,
                )
                seg = self._upsert_linear_wall(idx, prev_contact, pos_xz, normal)
                self._confirmed_leg_hits += 1
                return AirWallAssessment(
                    kind=BarrierKind.CONFIRMED_AIR_WALL,
                    suppress_jump=True,
                    barrier=seg,
                    suggested_probe_bearings_deg=probe_bearings,
                    same_wall_hits=seg.hits,
                    should_abort_unreachable=self._confirmed_leg_hits >= self.max_confirmed_rehits,
                    reason="collinear_lateral_stall_confirmed_air_wall",
                )
            updated = DynamicBarrierSegment(
                center_xz=prev.center_xz,
                normal_xz=prev.normal_xz,
                tangent_xz=prev.tangent_xz,
                half_width_m=prev.half_width_m,
                thickness_m=prev.thickness_m,
                kind=prev.kind,
                hits=prev.hits + 1,
            )
            self._barriers[idx] = updated
            return AirWallAssessment(
                kind=updated.kind,
                suppress_jump=True,
                barrier=updated,
                suggested_probe_bearings_deg=(
                    () if updated.kind == BarrierKind.POINT_OBSTACLE else probe_bearings
                ),
                same_wall_hits=updated.hits,
                should_abort_unreachable=False,
                reason=(
                    "point_obstacle_same_spot_rehit"
                    if updated.kind == BarrierKind.POINT_OBSTACLE
                    else "flat_stall_same_spot_needs_lateral_probe"
                ),
            )

        cx = float(pos_xz[0]) + nx * self.barrier_forward_offset_m
        cz = float(pos_xz[1]) + nz * self.barrier_forward_offset_m
        seg = DynamicBarrierSegment(
            center_xz=(round(cx, 4), round(cz, 4)),
            normal_xz=normal,
            tangent_xz=(tx, tz),
            half_width_m=self.point_half_width_m,
            thickness_m=0.60,
            kind=BarrierKind.SUSPECTED_AIR_WALL,
            hits=1,
        )
        self._barriers.append(seg)
        return AirWallAssessment(
            kind=BarrierKind.SUSPECTED_AIR_WALL,
            suppress_jump=True,
            barrier=seg,
            suggested_probe_bearings_deg=probe_bearings,
            same_wall_hits=1,
            should_abort_unreachable=False,
            reason="flat_high_cov_stall_without_jump_prompt",
        )

    def record_lateral_probe(
        self,
        *,
        start_xz: Point2D,
        after_lateral_xz: Point2D,
        after_push_xz: Point2D,
        blocked_dir_xz: Point2D,
        push_stalled: bool,
        jump_prompt_visible: bool,
    ) -> AirWallAssessment:
        """根据「横移再沿原法向推进」的探墙结果，明确区分点状障碍与线性空气墙。"""
        if jump_prompt_visible:
            return AirWallAssessment(
                kind=BarrierKind.KNOWN_TERRAIN,
                suppress_jump=False,
                barrier=None,
                suggested_probe_bearings_deg=(),
                same_wall_hits=0,
                should_abort_unreachable=False,
                reason="probe_saw_jump_prompt",
            )
        normal = _normalize_2d(blocked_dir_xz[0], blocked_dir_xz[1])
        if normal is None:
            return AirWallAssessment(
                kind=BarrierKind.NONE,
                suppress_jump=True,
                barrier=None,
                suggested_probe_bearings_deg=(),
                same_wall_hits=0,
                should_abort_unreachable=False,
                reason="zero_direction",
            )
        nx, nz = normal
        tx, tz = (-nz, nx)
        lateral_dt = abs((after_lateral_xz[0] - start_xz[0]) * tx + (after_lateral_xz[1] - start_xz[1]) * tz)
        forward_dn = (after_push_xz[0] - after_lateral_xz[0]) * nx + (after_push_xz[1] - after_lateral_xz[1]) * nz

        matched = self._find_matching_barrier_index(start_xz, normal)
        if lateral_dt >= self.min_lateral_sep_m and (not push_stalled) and forward_dn >= 0.45:
            # 横移后沿原法向畅通推进 -> 仅是树/花盆/NPC 等点状障碍，保留窄封边不误扩成空气墙。
            bar = None
            if matched is not None:
                old = self._barriers[matched[0]]
                bar = DynamicBarrierSegment(
                    center_xz=old.center_xz,
                    normal_xz=old.normal_xz,
                    tangent_xz=old.tangent_xz,
                    half_width_m=self.point_half_width_m,
                    thickness_m=old.thickness_m,
                    kind=BarrierKind.POINT_OBSTACLE,
                    hits=old.hits,
                )
                self._barriers[matched[0]] = bar
            return AirWallAssessment(
                kind=BarrierKind.POINT_OBSTACLE,
                suppress_jump=True,
                barrier=bar,
                suggested_probe_bearings_deg=(),
                same_wall_hits=bar.hits if bar is not None else 0,
                should_abort_unreachable=False,
                reason="lateral_probe_bypassed_point_obstacle",
            )

        if lateral_dt >= self.min_lateral_sep_m and forward_dn < self.max_stall_disp_m and (
            push_stalled or forward_dn <= 0.12
        ):
            # 切向可滑动而法向依然死锁在同一条线 -> 确证为线性空气墙。
            idx = matched[0] if matched is not None else None
            seg = self._upsert_linear_wall(idx, start_xz, after_lateral_xz, normal)
            self._confirmed_leg_hits += 1
            return AirWallAssessment(
                kind=BarrierKind.CONFIRMED_AIR_WALL,
                suppress_jump=True,
                barrier=seg,
                suggested_probe_bearings_deg=(),
                same_wall_hits=seg.hits,
                should_abort_unreachable=self._confirmed_leg_hits >= self.max_confirmed_rehits,
                reason="lateral_probe_confirmed_linear_air_wall",
            )

        bar = self._barriers[matched[0]] if matched is not None else None
        return AirWallAssessment(
            kind=BarrierKind.SUSPECTED_AIR_WALL,
            suppress_jump=True,
            barrier=bar,
            suggested_probe_bearings_deg=(),
            same_wall_hits=bar.hits if bar is not None else 1,
            should_abort_unreachable=False,
            reason="lateral_probe_inconclusive",
        )

    def stamp_onto_grid(
        self,
        grid: WeightedTraversableGrid,
        world_grid: WorldGrid,
        *,
        margin_m: float = 0.15,
    ) -> WeightedTraversableGrid:
        """将当前会话的动态禁行切片写入新的 `WeightedTraversableGrid` 副本（自动失效 A* 搜索缓存）。"""
        return stamp_barriers_onto_grid(grid, world_grid, self._barriers, margin_m=margin_m)


def stamp_barriers_onto_grid(
    grid: WeightedTraversableGrid,
    world_grid: WorldGrid,
    barriers: Collection[DynamicBarrierSegment],
    *,
    margin_m: float = 0.15,
) -> WeightedTraversableGrid:
    """将动态禁行切片写入栅格代价副本（不原地修改原 `grid.cost`，保证 `_SearchCache` 一致性）。"""
    bar_list = tuple(barriers)
    if not bar_list:
        return grid
    gh, gw = grid.shape
    new_cost = grid.cost.copy()
    mpc = max(0.1, float(world_grid.meters_per_cell))
    sx = float(gw) / float(max(1, int(world_grid.width)))
    sy = float(gh) / float(max(1, int(world_grid.height)))
    changed = False
    for bar in bar_list:
        reach_m = max(bar.half_width_m, bar.thickness_m * 0.5) + max(0.0, float(margin_m)) + mpc
        cu, cv = world_grid.continuous_world_position(bar.center_xz[0], bar.center_xz[1])
        cu_g, cv_g = cu * sx, cv * sy
        rad_x = int(math.ceil((reach_m / mpc) * sx)) + 1
        rad_y = int(math.ceil((reach_m / mpc) * sy)) + 1
        c0 = max(0, int(math.floor(cu_g)) - rad_x)
        c1 = min(gw - 1, int(math.floor(cu_g)) + rad_x)
        r0 = max(0, int(math.floor(cv_g)) - rad_y)
        r1 = min(gh - 1, int(math.floor(cv_g)) + rad_y)
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if not np.isfinite(new_cost[r, c]):
                    continue
                wx, wz = world_grid.continuous_cell_to_world((c + 0.5) / sx, (r + 0.5) / sy)
                if bar.contains_point(wx, wz, margin_m=margin_m):
                    new_cost[r, c] = np.inf
                    changed = True
    if not changed:
        return grid
    return WeightedTraversableGrid(
        cost=new_cost,
        jump_mask=grid.jump_mask,
        terrain_code=grid.terrain_code,
        resolution_px=grid.resolution_px,
        pano_w=grid.pano_w,
        pano_h=grid.pano_h,
        origin_px=grid.origin_px,
        meta=dict(grid.meta),
        terrain=grid.terrain,
    )


__all__ = [
    "AirWallAssessment",
    "BarrierKind",
    "DynamicAirWallTracker",
    "DynamicBarrierSegment",
    "stamp_barriers_onto_grid",
]

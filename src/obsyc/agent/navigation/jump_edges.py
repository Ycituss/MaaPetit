"""高度阶梯过滤与跳跃边表：让 2D 加权 A* 认识 0.6 m 台地。

为什么必须做：navmesh 自身 12,363 对共享边连通多边形的 `max|Δh|` 只有 0.325 m，说明
游戏把 ≥0.6 m 的台阶判为"不能直接走上去"；而栅格 8 邻接会凭空造出跨台阶的边。实测
生产 `weighted_astar_plan` 在 2000 组随机起终点上有 73.9% 的路径含这种非法台阶。
但只加台阶过滤会让 39% 的起终点不可达（目标常在上层台地），所以跳跃边是必需项，
两者必须同时启用。

保守优先：本游戏没有常驻 HUD 小地图，yaw 无法靠人工纠偏，宁可判"不可达"也不能给出
走到一半卡住的路径。所有跳边都要求**起跳点与落点都安全**（8 邻可走 ≥3、同一高程连通域
≥20 格），跳跃高度/落差不超出上限（上 1 层 / 下 2 层）。跳跃是**固定速度**的 Root Motion
动作（空中 1.4~1.8 m/s，与地面速度无关），水平跨度上限只有 0.6 m，所以**跨缝跳默认关闭**，
只剩台阶跳。

坐标约定：跳边表一律用**扁平格索引** `idx = gy * grid_w + gx`（与 `cost.ravel()` 同序）。
高程场按 world grid（NavGrid 208×144，0.6 m/格）生成，再映射到任意分辨率的加权栅格。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

from obsyc.agent.img_types import F32Array, Frame, MaskBool

# --------------------------------------------------------------------------------------
# 常数（实测 / 用户实机确认 / 推导；数据见 .build/pathfind/ALGO_REPORT.md §1.3 §8）
# --------------------------------------------------------------------------------------
LEVEL_M: float = 0.60               # 实测：高度直方图 0.6 m 成峰（层数残差 p50 = 25 mm）
WALK_STEP_TOL: float = 0.33         # 实测：12,363 对 navmesh 连通多边形 max|Δh| = 0.325 m
STEP_DOWN_FREE: float = WALK_STEP_TOL                  # 0.33 实机验证：0.6 m 跌落亦受空气墙阻挡并点亮 [␣] 跳跃提示，不可直接走下
JUMP_UP_MAX: float = LEVEL_M + WALK_STEP_TOL           # 0.93 **用户实机确认** jump_up_levels=1：只能跳上一格台阶
JUMP_DOWN_MAX: float = 2.0 * LEVEL_M + WALK_STEP_TOL   # 1.53 推导 jump_down_levels=2：>2 层落差不可恢复
# 跳边生成规则版本号：v1 为旧版 STEP_DOWN_FREE=0.93（不含单层 0.6 m 下跳边），v2 起要求单层下阶同样生成显式跳边。
JUMP_RULES_VERSION: int = 2
GAP_CELLS: int = 1                  # 用户实机确认：跳跃水平跨度上限 1 格（0.6 m）。r>=2 才存在"中间不可走格"，
                                    # 故 0.6 m 栅格上跨缝跳事实上关闭（只剩上下台阶跳），保守优先。
JUMP_TAKEOFF_S: float = 0.23        # 实测：骤停 0.10 s + 下蹲蓄力 0.13 s（起跳不是瞬时，是两段）
JUMP_SPEED_MPS: float = 1.60        # 实测：空中水平 1.4~1.8 m/s。**与地面速度无关** —— walk(3.0) 与
                                    # sprint(4.2) 的空中速度都是 ~1.5，说明跳跃是固定速度的动画，
                                    # 不会随跑速缩放；地面越快，跳跃掉的百分比越大（walk −50%，sprint −65%）。
JUMP_LANDING_S: float = 0.35        # 实测：落地停顿 0.08 s + 重新加速回满速 0.27 s。
                                    # 缺这一项会低估跳跃代价约 1.7 倍（旧模型总 0.70 s vs 实测 0.95 s）。
JUMP_RISK_S: float = 0.15           # 设计值：风险附加，防"能跳就跳"的抖动
FALL_PEN_PER_M: float = 0.25        # 设计值：跳下每米落差风险
LANDING_MIN_WALK_NB: int = 3        # 推导：端点 8 邻可走数下限（防跳进 1 格孤岛）
LANDING_MIN_COMP: int = 20          # 推导：端点高程连通域下限
SEC_PER_CELL_WALK: float = 0.2052   # 实测：walk 205.2 ms/格（0.6 m；旧值 0.206 差 0.4%）
SPEED_WALK_MPS: float = LEVEL_M / SEC_PER_CELL_WALK   # 2.913 m/s（实测推导）
MIN_HEIGHT_COVER: float = 0.55      # 降级判据：可走格中有限高度占比低于此值即退回纯 2D

_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
)
_KIND_UP, _KIND_DOWN, _KIND_GAP = 0, 1, 2
_KIND_NAMES = {_KIND_UP: "up", _KIND_DOWN: "down", _KIND_GAP: "gap"}

DEGRADE_NOTE = "坡度/台阶信息缺失，寻路退回纯 2D（历史基线约 26% 可执行），规划出的路径可能不可执行"


@dataclass(frozen=True)
class JumpTable:
    """有向跳边表（栅格索引空间）。`by_src[u] = ((v, cost, kind), ...)`，元素按代价升序。"""

    by_src: dict[int, tuple[tuple[int, float, int], ...]]
    edges: frozenset[tuple[int, int]]
    kinds: dict[str, int]

    @property
    def count(self) -> int:
        return len(self.edges)

    def successors(self, index: int) -> tuple[tuple[int, float, int], ...]:
        return self.by_src.get(index, ())


@dataclass
class HeightTerrain:
    """高程场 + 跳边表；`height` 与栅格同形，NaN 表示高度未知（不阻塞，保持旧行为）。"""

    height: F32Array
    cell_meters: float
    jumps: JumpTable | None = None
    rules_version: int = JUMP_RULES_VERSION

    def step_ok(self, h0: float, h1: float) -> bool:
        """单步高度是否可直接走（NaN 参与比较恒为 False，故未知高度不阻塞）。"""
        dh = float(h1) - float(h0)
        return not (dh > WALK_STEP_TOL or dh < -STEP_DOWN_FREE)

    def jump_pairs(self) -> set[tuple[int, int]]:
        return set(self.jumps.edges) if self.jumps is not None else set()

    def npz_arrays(self) -> dict[str, Frame]:
        """把高程场与跳边表摊平成 npz 字段（随机栅格一起持久化，重启零重算）。"""
        out: dict[str, Frame] = {
            "terrain_height": self.height.astype(np.float32),
            "terrain_cell_m": np.asarray([self.cell_meters], dtype=np.float32),
            "jump_rules_version": np.asarray([int(self.rules_version)], dtype=np.int32),
        }
        if self.jumps is None or not self.jumps.edges:
            return out
        rows = [(u, v, c, k) for u, lst in self.jumps.by_src.items() for (v, c, k) in lst]
        out["jump_u"] = np.asarray([r[0] for r in rows], dtype=np.int32)
        out["jump_v"] = np.asarray([r[1] for r in rows], dtype=np.int32)
        out["jump_cost"] = np.asarray([r[2] for r in rows], dtype=np.float32)
        out["jump_kind"] = np.asarray([r[3] for r in rows], dtype=np.int8)
        return out

    @classmethod
    def from_npz(cls, data: Any) -> "HeightTerrain | None":
        try:
            height = np.asarray(data["terrain_height"], dtype=np.float32)
            cell_m = float(np.asarray(data["terrain_cell_m"], dtype=np.float32)[0])
        except (KeyError, IndexError, TypeError, ValueError):
            return None
        if height.ndim != 2 or not np.isfinite(cell_m) or cell_m <= 0.0:
            return None
        raw_ver = 1
        if "jump_rules_version" in data:
            try:
                raw_ver = int(np.asarray(data["jump_rules_version"], dtype=np.int32).reshape(-1)[0])
            except (IndexError, TypeError, ValueError):
                raw_ver = 1
        if raw_ver != JUMP_RULES_VERSION:
            # 旧版规则序列化的跳边表缺少单层下跳边，保留高程场并清空跳边表以触发加载侧自动重建。
            return cls(height, cell_m, None, rules_version=raw_ver)
        if not all(k in data for k in ("jump_u", "jump_v", "jump_cost")):
            return cls(height, cell_m, None, rules_version=raw_ver)
        kinds = data["jump_kind"] if "jump_kind" in data else np.full(len(data["jump_u"]), _KIND_GAP, np.int8)
        by_src: dict[int, list[tuple[int, float, int]]] = {}
        counts: dict[str, int] = {"up": 0, "down": 0, "gap": 0}
        for u, v, c, k in zip(data["jump_u"].tolist(), data["jump_v"].tolist(),
                              data["jump_cost"].tolist(), kinds.tolist()):
            by_src.setdefault(int(u), []).append((int(v), float(c), int(k)))
            counts[_KIND_NAMES.get(int(k), "gap")] += 1
        table = JumpTable({k: tuple(sorted(v, key=lambda t: t[1])) for k, v in by_src.items()},
                          frozenset((int(u), int(v)) for u, v, _c, _k in
                                    zip(data["jump_u"].tolist(), data["jump_v"].tolist(),
                                        data["jump_cost"].tolist(), kinds.tolist())), counts)
        return cls(height, cell_m, table, rules_version=raw_ver)


def _shift[T: np.generic](arr: NDArray[T], dy: int, dx: int, fill: float) -> NDArray[T]:
    """`out[y, x] = arr[y + dy, x + dx]`，越界填 `fill`（不用 `roll`，避免环绕假边）。"""
    out = np.full_like(arr, fill)
    gh, gw = arr.shape
    ys, yd = (slice(0, gh - dy), slice(dy, gh)) if dy >= 0 else (slice(-dy, gh), slice(0, gh + dy))
    xs, xd = (slice(0, gw - dx), slice(dx, gw)) if dx >= 0 else (slice(-dx, gw), slice(0, gw + dx))
    out[ys, xs] = arr[yd, xd]
    return out


def _step_components(walk: MaskBool, height: F32Array) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """按 `|Δh| <= 0.33` 断边的连通域：端点仍在同一"可走层"里才算安全。"""
    gh, gw = walk.shape
    lab = np.full(gh * gw, -1, dtype=np.int32)
    walk_flat, h_flat, cid = walk.ravel().tolist(), height.ravel().tolist(), 0
    for start in range(gh * gw):
        if not walk_flat[start] or lab[start] >= 0:
            continue
        lab[start], stack = cid, [start]
        while stack:
            u = stack.pop()
            y, x = divmod(u, gw)
            hu = h_flat[u]
            for dy, dx, _s in _NEIGHBORS_8:
                ny, nx = y + dy, x + dx
                if ny < 0 or ny >= gh or nx < 0 or nx >= gw:
                    continue
                v = ny * gw + nx
                if not walk_flat[v] or lab[v] >= 0 or abs(h_flat[v] - hu) > WALK_STEP_TOL:
                    continue
                lab[v] = cid
                stack.append(v)
        cid += 1
    sizes = np.bincount(lab[lab >= 0], minlength=max(1, cid)).astype(np.int32)
    return lab.reshape(gh, gw), sizes


@dataclass(frozen=True)
class WorldJumpEdges:
    """world grid（0.6 m）索引空间的有向跳边；映射到目标栅格后再算代价。"""

    u: NDArray[np.int32]
    v: NDArray[np.int32]
    kind: NDArray[np.int8]
    dh: F32Array

    def __len__(self) -> int:
        return int(self.u.size)


def build_jump_edges(
    height: F32Array, walkable: MaskBool, *, min_walk_nb: int = LANDING_MIN_WALK_NB,
    min_comp: int = LANDING_MIN_COMP,
) -> WorldJumpEdges:
    """在 world grid 上生成跳边：上跳 1 层 / 下跳 1~2 层 / 跨缝（起跳点与落点都必须安全）。

    游戏**无耐力、无跳跃冷却**（用户实机确认），所以不需要任何连跳状态机或耐力预算，
    跳边可以全量生成、A* 里可以连续使用。
    """
    h = np.asarray(height, dtype=np.float32)
    walk = np.asarray(walkable, dtype=bool) & np.isfinite(h)
    gh, gw = h.shape
    nb_ok = np.zeros((gh, gw), dtype=np.int8)
    for dy, dx, _s in _NEIGHBORS_8:
        nb_ok += _shift(walk, dy, dx, False).astype(np.int8)
    lab, sizes = _step_components(walk, h)
    safe = walk & (nb_ok >= int(min_walk_nb)) & (sizes[np.where(lab >= 0, lab, 0)] >= int(min_comp))

    def _collect(mask: MaskBool, dy: int, dx: int, kind: int, dh: F32Array) -> tuple[Frame, ...]:
        ys, xs = np.nonzero(mask)
        u = ys * gw + xs
        return (u.astype(np.int32), (u + dy * gw + dx).astype(np.int32),
                np.full(u.size, kind, dtype=np.int8), dh[ys, xs].astype(np.float32))

    parts: list[tuple[Frame, ...]] = []
    for dy, dx, _s in _NEIGHBORS_8:
        dh = _shift(h, dy, dx, np.nan) - h
        ends = _shift(safe, dy, dx, False)          # 起点安全由 safe 提供，落点用平移后的 safe
        base = safe & ends
        parts.append(_collect(base & (dh > WALK_STEP_TOL) & (dh <= JUMP_UP_MAX), dy, dx, _KIND_UP, dh))
        parts.append(_collect(base & (dh < -STEP_DOWN_FREE) & (dh >= -JUMP_DOWN_MAX), dy, dx, _KIND_DOWN, dh))
    # 跨缝：正交方向、跳距 <= GAP_CELLS 格、中间格不可走（不跨宽河/深水）。GAP_CELLS=1 时无跨缝边。
    for r in range(2, max(1, int(GAP_CELLS)) + 1):
        for dy, dx in ((r, 0), (-r, 0), (0, r), (0, -r)):
            dh = _shift(h, dy, dx, np.nan) - h
            mid_walk = _shift(walk, dy // r, dx // r, False)
            ok = (safe & _shift(safe, dy, dx, False) & _shift(walk, dy, dx, False) & (~mid_walk)
                  & (dh <= JUMP_UP_MAX) & (dh >= -JUMP_DOWN_MAX))
            parts.append(_collect(ok, dy, dx, _KIND_GAP, dh))
    u = np.concatenate([p[0] for p in parts])
    v = np.concatenate([p[1] for p in parts])
    kind = np.concatenate([p[2] for p in parts])
    dh = np.concatenate([p[3] for p in parts])
    keep = u != v
    return WorldJumpEdges(u[keep], v[keep], kind[keep], dh[keep])


def jump_cost_units(kind: int, dh: float, horiz_m: float, cell_meters: float) -> float:
    """跳边代价换算成 A* 的"格单位"：`1 单位 = 水平 cell_meters 米的步行时间`。"""
    sec_per_unit = max(1e-6, cell_meters / SPEED_WALK_MPS)
    sec = JUMP_TAKEOFF_S + max(0.0, horiz_m) / JUMP_SPEED_MPS + JUMP_LANDING_S + JUMP_RISK_S
    if kind == _KIND_DOWN:
        sec += abs(dh) * FALL_PEN_PER_M
    elif kind == _KIND_GAP:
        sec += 0.10 * max(0.0, abs(dh) - 0.3)
    return sec / sec_per_unit


def resample_height(height: Frame, shape: tuple[int, int]) -> F32Array:
    """把 world grid 高度最近邻重采样到目标栅格（同尺寸时逐格一致，不做插值）。"""
    h = np.asarray(height, dtype=np.float32)
    gh, gw = int(shape[0]), int(shape[1])
    if h.shape == (gh, gw):
        return h.copy()
    rows = np.clip(np.floor((np.arange(gh) + 0.5) * h.shape[0] / float(gh)).astype(np.int64), 0, h.shape[0] - 1)
    cols = np.clip(np.floor((np.arange(gw) + 0.5) * h.shape[1] / float(gw)).astype(np.int64), 0, h.shape[1] - 1)
    return h[np.ix_(rows, cols)].astype(np.float32)


def _snap_dst(
    rows: NDArray[np.int64], cols: NDArray[np.int64], dst_walk: MaskBool, dst_h: F32Array, radius: int = 2,
) -> NDArray[np.int64]:
    """world 格落点若在目标栅格不可走，就近吸附到同高程级的可走格；失败返回 -1。"""
    gh, gw = dst_walk.shape
    out = np.full(rows.size, -1, dtype=np.int64)
    for n, (r0, c0) in enumerate(zip(rows.tolist(), cols.tolist())):
        want, best, best_d = float(dst_h[r0, c0]), -1, None
        for rad in range(0, int(radius) + 1):
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    if max(abs(dr), abs(dc)) != rad:
                        continue
                    r, c = r0 + dr, c0 + dc
                    if not (0 <= r < gh and 0 <= c < gw) or not dst_walk[r, c]:
                        continue
                    if abs(float(dst_h[r, c]) - want) > WALK_STEP_TOL:
                        continue
                    d = dr * dr + dc * dc
                    if best_d is None or d < best_d:
                        best, best_d = r * gw + c, d
            if best >= 0:
                break
        out[n] = best
    return out


def remap_jump_edges(
    edges: WorldJumpEdges, src_shape: tuple[int, int], dst_shape: tuple[int, int],
    dst_walkable: MaskBool, dst_height: F32Array, cell_meters: float,
) -> JumpTable:
    """把 world 索引的跳边映射到目标栅格，并在目标栅格度量下重算代价。"""
    src_h, src_w = int(src_shape[0]), int(src_shape[1])
    dst_h, dst_w = int(dst_shape[0]), int(dst_shape[1])
    rows = np.clip(np.floor((np.arange(src_h) + 0.5) * dst_h / float(src_h)).astype(np.int64), 0, dst_h - 1)
    cols = np.clip(np.floor((np.arange(src_w) + 0.5) * dst_w / float(src_w)).astype(np.int64), 0, dst_w - 1)
    walk = np.asarray(dst_walkable, dtype=bool)
    used = np.unique(np.concatenate([edges.u, edges.v])) if len(edges) else np.zeros(0, np.int64)
    uy, ux = np.divmod(used, src_w)
    mapped = _snap_dst(rows[uy], cols[ux], walk, np.asarray(dst_height, dtype=np.float32))
    lut = dict(zip(used.tolist(), mapped.tolist()))
    by_src: dict[int, list[tuple[int, float, int]]] = {}
    pairs: set[tuple[int, int]] = set()
    kinds = {"up": 0, "down": 0, "gap": 0}
    for a, b, k, dh in zip(edges.u.tolist(), edges.v.tolist(), edges.kind.tolist(), edges.dh.tolist()):
        u, v = lut.get(a, -1), lut.get(b, -1)
        if u < 0 or v < 0 or u == v or (u, v) in pairs:
            continue
        ay, ax = divmod(u, dst_w)
        by, bx = divmod(v, dst_w)
        horiz = float(np.hypot(ay - by, ax - bx)) * cell_meters
        pairs.add((u, v))
        by_src.setdefault(u, []).append((v, jump_cost_units(int(k), float(dh), horiz, cell_meters), int(k)))
        kinds[_KIND_NAMES.get(int(k), "gap")] += 1
    return JumpTable({u: tuple(sorted(v, key=lambda t: t[1])) for u, v in by_src.items()},
                     frozenset(pairs), kinds)


def load_or_build_jump_edges(cache_path: Path | str | None, key: str, builder: Callable[[], WorldJumpEdges]) -> WorldJumpEdges:
    """按 `key`（含跳边规则版本 + navmesh 路径 + mtime + size + 栅格参数）读写 npz，避免每次重建图都重算。"""
    versioned_key = f"jv{JUMP_RULES_VERSION}:{key}"
    if cache_path is not None:
        try:
            with np.load(Path(cache_path), allow_pickle=False) as data:
                if str(data["key"].tobytes().decode("utf-8")) == versioned_key:
                    return WorldJumpEdges(data["u"].astype(np.int32), data["v"].astype(np.int32),
                                          data["kind"].astype(np.int8), data["dh"].astype(np.float32))
        except (OSError, KeyError, ValueError, TypeError):
            pass
    edges = builder()
    if cache_path is not None:
        try:
            path = Path(cache_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as stream:
                np.savez_compressed(stream, key=np.frombuffer(versioned_key.encode("utf-8"), dtype=np.uint8),
                                    u=edges.u, v=edges.v, kind=edges.kind, dh=edges.dh)
            tmp.replace(path)
        except OSError:
            pass
    return edges


def rebuild_terrain_jumps(terrain: HeightTerrain, walkable: MaskBool) -> HeightTerrain:
    """当旧版缓存 `HeightTerrain` 规则版本过期时，基于已持久化高程与可走掩码自动重建新版跳边表。

    对非 1:1 细粒度栅格（如默认 `16 px` 世界格 / `6 px` 导航格，`cell_meters ≈ 0.225 m < 0.6 m`），
    先降采样回 `0.6 m` 世界格空间生成跳边再经 `remap_jump_edges` 吸附映射回导航栅格，
    保证台阶跨 1 细格缝隙不断连且跳跃代价与 `build_grid_terrain` 一致。
    """
    walk = np.asarray(walkable, dtype=bool)
    h = np.asarray(terrain.height, dtype=np.float32)
    cell_m = float(terrain.cell_meters)
    if walk.shape != h.shape or not np.isfinite(h).any() or not (np.isfinite(cell_m) and cell_m > 0.0):
        return HeightTerrain(h, cell_m, None, rules_version=JUMP_RULES_VERSION)
    gh, gw = int(h.shape[0]), int(h.shape[1])
    if cell_m < LEVEL_M * 0.85:
        src_h = max(1, int(round(gh * cell_m / LEVEL_M)))
        src_w = max(1, int(round(gw * cell_m / LEVEL_M)))
        world_h = resample_height(h, (src_h, src_w))
        world_walk = np.zeros((src_h, src_w), dtype=bool)
        for wr in range(src_h):
            r0 = int(np.floor(wr * gh / float(src_h)))
            r1 = max(r0 + 1, int(np.ceil((wr + 1) * gh / float(src_h))))
            for wc in range(src_w):
                c0 = int(np.floor(wc * gw / float(src_w)))
                c1 = max(c0 + 1, int(np.ceil((wc + 1) * gw / float(src_w))))
                if np.isfinite(world_h[wr, wc]) and bool(np.any(walk[r0:r1, c0:c1])):
                    world_walk[wr, wc] = True
        edges = build_jump_edges(world_h, world_walk)
        jumps = remap_jump_edges(edges, (src_h, src_w), (gh, gw), walk, h, cell_m)
    else:
        edges = build_jump_edges(h, walk)
        jumps = remap_jump_edges(edges, (gh, gw), (gh, gw), walk, h, cell_m)
    return HeightTerrain(h, cell_m, jumps, rules_version=JUMP_RULES_VERSION)


def height_cover(height: Frame, walkable: MaskBool) -> float:
    """可走格中高度有限的占比；用于"高度场不可用就退回 2D"的判据。"""
    walk = np.asarray(walkable, dtype=bool)
    if not walk.any():
        return 0.0
    return float(np.mean(np.isfinite(np.asarray(height, dtype=np.float32)[walk])))


def build_grid_terrain(
    nav_height: Frame, *, walkable: MaskBool, grid_shape: tuple[int, int], cell_meters: float,
    nav_walkable: MaskBool | None = None, min_cover: float = MIN_HEIGHT_COVER,
    cache_path: Path | str | None = None, cache_key: str = "",
) -> HeightTerrain | None:
    """构建目标栅格的高程场 + 跳边表；高度不可用（NaN 过多 / 尺度非法）时返回 None 由调用方退化。"""
    h = np.asarray(nav_height, dtype=np.float32)
    if h.ndim != 2 or h.size == 0 or not np.isfinite(h).any():
        return None
    if not (np.isfinite(cell_meters) and float(cell_meters) > 0.0):
        return None
    dst_shape = (int(grid_shape[0]), int(grid_shape[1]))
    height = resample_height(h, dst_shape)
    walk = np.asarray(walkable, dtype=bool)
    if walk.shape != dst_shape or height_cover(height, walk) < float(min_cover):
        return None
    src_walk = np.isfinite(h) if nav_walkable is None else (np.asarray(nav_walkable, dtype=bool) & np.isfinite(h))
    edges = load_or_build_jump_edges(
        cache_path, cache_key or f"{h.shape}:{dst_shape}:{cell_meters:.6f}",
        lambda: build_jump_edges(h, src_walk),
    )
    jumps = remap_jump_edges(edges, (h.shape[0], h.shape[1]), dst_shape, walk, height, float(cell_meters))
    return HeightTerrain(height, round(float(cell_meters), 6), jumps)


__all__ = [
    "DEGRADE_NOTE", "FALL_PEN_PER_M", "GAP_CELLS", "HeightTerrain", "JUMP_DOWN_MAX", "JUMP_LANDING_S",
    "JUMP_RISK_S", "JUMP_RULES_VERSION", "JUMP_SPEED_MPS", "JUMP_TAKEOFF_S", "JUMP_UP_MAX", "JumpTable",
    "LANDING_MIN_COMP", "LANDING_MIN_WALK_NB", "LEVEL_M", "MIN_HEIGHT_COVER", "STEP_DOWN_FREE", "WALK_STEP_TOL",
    "WorldJumpEdges", "build_grid_terrain", "build_jump_edges", "height_cover", "jump_cost_units",
    "load_or_build_jump_edges", "rebuild_terrain_jumps", "remap_jump_edges", "resample_height",
]

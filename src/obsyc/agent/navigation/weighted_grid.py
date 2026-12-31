"""加权可行走栅格、地形分层（桥 / 矮崖 / 陡崖 / 窄河 / 宽河）与保跳跃点 A* 规划。

关键设计约束（基于 `#102` 实机量化测量）：
- 悬崖严禁用绝对亮度（右侧暗角雪地与悬崖绝对亮度重叠），必须用双尺度局部垂直相对亮度骤降
  `dL >= 24`（短窗捕细矮崖，长窗防厚多层陡崖中部断裂），按连续垂直高度区分 1 层与多层。
- 木桥先于水域打通（`cost=1.0`），宽河经深水核心测地膨胀防岸边误标成可跳窄河。
- 视线简化保留 `jump=True` 及其紧邻起跳/落地点。

职责边界：**地形分类与硬可行域（水面/虚空/悬崖/桥）全部在 `terrain_cost.py` / `terrain_layers.py`**，
本模块只保留"栅格容器 + 全景工厂入口 + 视线抽稀 + A* 主体"。这样几个模块都能继续长，不必互相挤行数。
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
import heapq
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from numpy.typing import NDArray

from obsyc.agent.img_types import F32Array, MaskBool, U8Array
from .jump_edges import JUMP_RULES_VERSION, STEP_DOWN_FREE, WALK_STEP_TOL, HeightTerrain, rebuild_terrain_jumps
from .terrain_cost import (   # noqa: F401  再导出：下游一直从这里导入这些名字
    TERRAIN_BRIDGE, TERRAIN_BUILDING, TERRAIN_CLIFF_1, TERRAIN_CLIFF_HIGH,
    TERRAIN_FLAT, TERRAIN_RIVER_NARROW, TERRAIN_TREE_TRUNK, TERRAIN_WATER_DEEP,
    HardMaskConfig, SEA_HEIGHT_M, _apply_hazard_soft_buffer, apply_hard_mask,
)
from .terrain_layers import (   # noqa: F401  再导出：像素分类与建筑掩膜编解码仍从这里可导
    _detect_cliffs_relative, _downsample_ratio, _extract_water_and_bridge, _iter_bbox,
    _split_narrow_and_wide_water, build_weighted_grid_from_panorama,
    capture_building_mask, decode_building_mask, encode_building_mask,
)

_SQRT2: float = math.sqrt(2.0)
_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, _SQRT2), (-1, 1, _SQRT2), (1, -1, _SQRT2), (1, 1, _SQRT2),
)
_INF: float = float("inf")
# 可达性预算上限：超过就不做跨分量闭包（宁可漏判，不可卡住建图）。
_REACH_MAX_COND_EDGES: int = 20000
_REACH_MAX_CLOSURE: int = 2_000_000

# --------------------------------------------------------------------------------------
# A/B 基准钩子：只有 `.build/pathfind2/pb_ab.py` 会改这两个开关，用来在同一批 2000 组
# 起终点上单独量化"八向启发式"与"连通域预判"的收益。运行时保持默认（全开）。
# --------------------------------------------------------------------------------------
_AB_OCTILE: bool = True
_AB_REACH: bool = True


@dataclass(frozen=True)
class WeightedWaypoint:
    """加权 A* 输出路点（`north_up_pano_px` 世界像素坐标）。"""

    x: float
    y: float
    jump: bool = False
    cost: float = 0.0


@dataclass(frozen=True)
class WeightedPath:
    """加权 A* 路径规划结果。"""

    waypoints: tuple[WeightedWaypoint, ...]
    total_cost: float
    reachable: bool


@dataclass
class _SearchCache:
    """A* 的一次性派生数据（边代价表 / 视线掩膜 / 连通域标签）。

    `cost`/`terrain` 用 `is` 比对做失效判定：栅格一旦被原地改写就必须重新赋值 cost
    （`block_jump_cell_edges` 等重建路径都是新建栅格，因此不会踩到脏缓存）。
    """

    cost: F32Array
    terrain: HeightTerrain | None
    steps: tuple[tuple[int, int, int, memoryview], ...]
    los: bytearray
    walkable: bytearray
    height_view: memoryview | None
    reach: _ReachIndex | None = None
    reach_failed: bool = False


@dataclass(frozen=True)
class _ReachIndex:
    """强连通分量 + 缩点 DAG 可达闭包（精确判不可达，O(1) 查询）。

    为什么不能只比无向连通域：实测 22/2000 组不可达里 21 组的起终点属于同一弱连通域，
    是"下得去、上不来"的单向陷阱。缩点 DAG 的跨分量边只有 51 条，闭包一共 285 个条目，
    所以精确可达性可以预先算完，查询退化成一次 `==` 加一次 set 成员判断。
    """

    labels: NDArray[np.int32]                      # 每格所属 SCC（-1 = 不可走）
    closure: dict[int, frozenset[int]]       # 只收录真有出边的 SCC

    def can_reach(self, a: int, b: int) -> bool:
        sa = int(self.labels[a])
        sb = int(self.labels[b])
        return sa == sb or sb in self.closure.get(sa, ())



@dataclass
class WeightedTraversableGrid:
    """2D 加权地形栅格（`cost=inf` 表示不可通行，`jump_mask=1` 表示需起跳通过）。"""

    cost: F32Array
    jump_mask: U8Array
    terrain_code: U8Array
    resolution_px: int = 6
    pano_w: int = 0
    pano_h: int = 0
    origin_px: tuple[float, float] = (0.0, 0.0)
    meta: dict[str, Any] = field(default_factory=dict)
    terrain: HeightTerrain | None = None
    # 搜索期派生缓存；不进 npz、不参与比较（`init=False` 保持构造签名不变）。
    _cache: _SearchCache | None = field(default=None, repr=False, compare=False, init=False)

    def __post_init__(self) -> None:
        self.cost = np.asarray(self.cost, dtype=np.float32)
        if self.cost.ndim != 2:
            raise ValueError(f"cost must be 2D, got shape {self.cost.shape}")
        gh, gw = self.cost.shape
        self.jump_mask = (np.asarray(self.jump_mask) > 0).astype(np.uint8)
        self.terrain_code = np.asarray(self.terrain_code, dtype=np.uint8)
        if self.jump_mask.shape != (gh, gw) or self.terrain_code.shape != (gh, gw):
            raise ValueError("jump_mask and terrain_code must match cost shape")
        self.resolution_px = max(1, int(self.resolution_px))
        if int(self.pano_w) <= 0:
            self.pano_w = gw * self.resolution_px
        if int(self.pano_h) <= 0:
            self.pano_h = gh * self.resolution_px
        # 高程场形状不匹配 = 最坏情况不崩：直接丢掉高程信息退回纯 2D（调用方负责告警）。
        if self.terrain is not None and tuple(self.terrain.height.shape) != (gh, gw):
            self.terrain = None

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.cost.shape[0]), int(self.cost.shape[1]))

    def in_bounds(self, gx: int, gy: int) -> bool:
        gh, gw = self.cost.shape
        return 0 <= gx < gw and 0 <= gy < gh

    def is_walkable(self, gx: int, gy: int) -> bool:
        return self.in_bounds(gx, gy) and bool(np.isfinite(self.cost[gy, gx]))

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        gh, gw = self.cost.shape
        gx = int(math.floor(float(x) / float(self.resolution_px)))
        gy = int(math.floor(float(y) / float(self.resolution_px)))
        return (max(0, min(gw - 1, gx)), max(0, min(gh - 1, gy)))

    def cell_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        r = float(self.resolution_px)
        return (min(float(self.pano_w - 1), (gx + 0.5) * r), min(float(self.pano_h - 1), (gy + 0.5) * r))

    def nearest_walkable_cell(
        self, gx: int, gy: int, *, max_radius: int = 8, prefer_no_jump: bool = True,
    ) -> tuple[int, int] | None:
        if self.is_walkable(gx, gy) and (not prefer_no_jump or self.jump_mask[gy, gx] == 0):
            return (gx, gy)
        best: tuple[float, int, int] | None = None
        for rad in range(0, max(0, int(max_radius)) + 1):
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    if max(abs(dx), abs(dy)) == rad and self.is_walkable(gx + dx, gy + dy):
                        key = math.hypot(dx, dy) + (1.5 if (prefer_no_jump and self.jump_mask[gy + dy, gx + dx] > 0) else 0.0)
                        best = (key, gx + dx, gy + dy) if best is None or key < best[0] else best
            if best is not None and (not prefer_no_jump or self.jump_mask[best[2], best[1]] == 0):
                return (best[1], best[2])
        return (best[1], best[2]) if best is not None else None

    def save(self, npz_path: Path | str) -> Path:
        """原子保存 `.npz` 压缩栅格（同目录临时文件 + `os.replace`）。"""
        target = Path(npz_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps({
            "resolution_px": int(self.resolution_px), "pano_w": int(self.pano_w), "pano_h": int(self.pano_h),
            "origin_px": [float(self.origin_px[0]), float(self.origin_px[1])], "meta": self.meta,
        }, ensure_ascii=False)
        extra = self.terrain.npz_arrays() if self.terrain is not None else {}
        fd, tmp_path = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(
                    stream, cost=self.cost.astype(np.float32),
                    jump_mask=self.jump_mask.astype(np.uint8),
                    terrain_code=self.terrain_code.astype(np.uint8),
                    meta_json=np.frombuffer(meta_json.encode("utf-8"), dtype=np.uint8),
                    **extra,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_path, target)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        return target

    @classmethod
    def load(cls, npz_path: Path | str) -> WeightedTraversableGrid:
        with np.load(Path(npz_path), allow_pickle=False) as data:
            cost = data["cost"].astype(np.float32)
            jump_mask = data["jump_mask"].astype(np.uint8)
            terrain_code = data["terrain_code"].astype(np.uint8)
            raw_meta = bytes(data["meta_json"].tolist()).decode("utf-8") if "meta_json" in data else "{}"
            terrain = HeightTerrain.from_npz(data) if "terrain_height" in data else None
        if terrain is not None and terrain.rules_version != JUMP_RULES_VERSION:
            terrain = rebuild_terrain_jumps(terrain, np.isfinite(cost))
        header = json.loads(raw_meta) if raw_meta else {}
        orig = header.get("origin_px", [0.0, 0.0])
        return cls(
            cost=cost, jump_mask=jump_mask, terrain_code=terrain_code, resolution_px=int(header.get("resolution_px", 6)),
            pano_w=int(header.get("pano_w", 0)), pano_h=int(header.get("pano_h", 0)),
            origin_px=(float(orig[0]), float(orig[1])), terrain=terrain,
            meta=dict(header.get("meta", {})) if isinstance(header.get("meta"), dict) else {},
        )


def choose_tree_approach_point(
    grid: WeightedTraversableGrid, tree_x: float, tree_y: float, *, standoff_px: float | None = None,
) -> tuple[float, float]:
    """挑选树干旁最靠近开放通道（邻域平地最多、避开双排树夹缝）的可通行站位点。"""
    res = float(grid.resolution_px)
    dist_base = max(res * 2.2, 15.0) if standoff_px is None else max(res, float(standoff_px))
    gh, gw = grid.shape
    flat_walk = np.isfinite(grid.cost) & (grid.jump_mask == 0)

    best_score, best_xy = -1e9, None
    seen: set[tuple[int, int]] = set()
    for mult in (0.9, 1.25, 1.65, 2.1):
        rad = dist_base * mult
        for k in range(16):
            ang = (2.0 * math.pi * k) / 16.0
            gx, gy = grid.world_to_cell(tree_x + math.cos(ang) * rad, tree_y + math.sin(ang) * rad)
            if (gx, gy) in seen or not grid.is_walkable(gx, gy):
                continue
            seen.add((gx, gy))
            cx, cy = grid.cell_to_world(gx, gy)
            d_px = math.hypot(cx - tree_x, cy - tree_y)
            if d_px < res * 0.7:
                continue
            open_r = float(np.mean(flat_walk[max(0, gy - 2) : min(gh, gy + 3), max(0, gx - 2) : min(gw, gx + 3)]))
            wide_r = float(np.mean(flat_walk[max(0, gy - 4) : min(gh, gy + 5), max(0, gx - 4) : min(gw, gx + 5)]))
            jump_pen = 2.0 if grid.jump_mask[gy, gx] > 0 else 0.0
            score = open_r * 2.2 + wide_r * 1.5 - jump_pen - abs(d_px - dist_base) / max(dist_base, 1.0) * 0.35
            if score > best_score:
                best_score, best_xy = score, (cx, cy)

    if best_xy is not None:
        return (round(best_xy[0], 2), round(best_xy[1], 2))
    near = grid.nearest_walkable_cell(*grid.world_to_cell(tree_x, tree_y), max_radius=10)
    if near is not None:
        cx, cy = grid.cell_to_world(*near)
        return (round(cx, 2), round(cy, 2))
    return (round(float(tree_x), 2), round(float(tree_y), 2))


def _supercover_cells(a: tuple[int, int], b: tuple[int, int]) -> list[tuple[int, int]]:
    x0, y0 = a
    x1, y1 = b
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x1 >= x0 else -1), (1 if y1 >= y0 else -1)
    cells, err, x, y = [(x0, y0)], dx - dy, x0, y0
    while (x, y) != (x1, y1):
        e2 = 2 * err
        step_x, step_y = e2 > -dy, e2 < dx
        if step_x and step_y:
            cells.extend([(x + sx, y), (x, y + sy)])
            x += sx
            y += sy
            err += dx - dy
        elif step_x:
            x += sx
            err -= dy
        else:
            y += sy
            err += dx
        cells.append((x, y))
    return cells


def _shift_arr[T: np.generic](arr: NDArray[T], dy: int, dx: int, fill: float) -> NDArray[T]:
    """`out[y, x] = arr[y + dy, x + dx]`，越界填 `fill`（不用 `roll`，避免环绕假边）。"""
    out = np.full_like(arr, fill)
    gh, gw = arr.shape
    ys, yd = (slice(0, gh - dy), slice(dy, gh)) if dy >= 0 else (slice(-dy, gh), slice(0, gh + dy))
    xs, xd = (slice(0, gw - dx), slice(dx, gw)) if dx >= 0 else (slice(-dx, gw), slice(0, gw + dx))
    out[ys, xs] = arr[yd, xd]
    return out


def _search_cache(grid: WeightedTraversableGrid) -> _SearchCache:
    """构建/复用 A* 的一次性派生数据（边代价表 + 视线掩膜）。

    为什么折叠成一张表：内循环里每个邻居原本要 3 次 numpy 标量取值 + 2 次函数调用
    （`math.isfinite` / `HeightTerrain.step_ok`）；折叠后每个邻居只剩一次 memoryview
    索引，并且四周留 1 格 `inf` 哨兵环，连边界判断都不需要（越界索引落进哨兵格）。
    """
    cache = grid._cache
    if cache is not None and cache.cost is grid.cost and cache.terrain is grid.terrain:
        return cache
    cost = grid.cost
    gh, gw = cost.shape
    pw = gw + 2
    walk = np.isfinite(cost)
    height = grid.terrain.height if grid.terrain is not None else None
    cost64 = cost.astype(np.float64)
    steps: list[tuple[int, int, int, memoryview]] = []
    for dy, dx, step_len in _NEIGHBORS_8:
        ok = _move_ok(walk, height, dy, dx)
        # 表按**目标格**索引（内循环只需一次 `tab[v]`）；走一步的代价用**目标格**的 cost（与原实现一致）。
        edge = np.where(ok, np.maximum(1.0, _shift_arr(cost64, dy, dx, 1.0)) * step_len, _INF)
        tab = _shift_arr(edge, -dy, -dx, _INF)
        padded = np.full((gh + 2, pw), _INF, dtype=np.float64)
        padded[1 : gh + 1, 1 : gw + 1] = tab
        steps.append((dy * pw + dx, dy, dx, memoryview(padded.reshape(-1))))
    los = (walk & (grid.jump_mask == 0) & (cost <= 1.05)).reshape(-1).tobytes()
    walk_bytes = walk.reshape(-1).tobytes()
    hv = None
    if height is not None:
        hv = memoryview(np.ascontiguousarray(height, dtype=np.float32).reshape(-1))
    cache = _SearchCache(cost, grid.terrain, tuple(steps), bytearray(los), bytearray(walk_bytes), hv)
    grid._cache = cache
    return cache


def _move_ok(walk: MaskBool, height: F32Array | None, dy: int, dx: int) -> MaskBool:
    """源格索引的"能不能走这一步"掩膜（`ok[y, x]` = (y,x) -> (y+dy, x+dx) 可走）。

    A* 的边代价表与连通性索引都由它生成，保证两边判据逐位一致（否则预判会误判不可达）。
    """
    ok = walk & _shift_arr(walk, dy, dx, False)
    if height is not None:
        dh = _shift_arr(height, dy, dx, np.nan) - height
        # NaN 参与比较恒为 False => 未知高度不阻塞（与 HeightTerrain.step_ok 完全一致）。
        ok &= ~((dh > WALK_STEP_TOL) | (dh < -STEP_DOWN_FREE))
    if dy and dx:      # 不切角：对角要求两个正交格都可走
        ok &= _shift_arr(walk, dy, 0, False) & _shift_arr(walk, 0, dx, False)
    return ok


def _tarjan_scc_csr(n_nodes: int, u: NDArray[np.int32], v: NDArray[np.int32]) -> NDArray[np.int32]:
    """基于 CSR 邻接的非递归 Tarjan 强连通分量（零外部 scipy 依赖）。"""
    labels = np.full(n_nodes, -1, dtype=np.int32)
    if n_nodes == 0:
        return labels
    if u.size == 0:
        return np.arange(n_nodes, dtype=np.int32)
    order = np.argsort(u, kind="mergesort")
    u_sorted = u[order]
    v_sorted = v[order].astype(np.int32, copy=False)
    indptr = np.empty(n_nodes + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(np.bincount(u_sorted, minlength=n_nodes), out=indptr[1:])

    disc = np.full(n_nodes, -1, dtype=np.int32)
    low = np.empty(n_nodes, dtype=np.int32)
    on_stack = np.zeros(n_nodes, dtype=bool)
    tarjan_stack: list[int] = []
    call_stack: list[tuple[int, int]] = []
    timer = 0
    scc_id = 0

    for start in range(n_nodes):
        if disc[start] != -1:
            continue
        if indptr[start] == indptr[start + 1]:
            disc[start] = timer
            timer += 1
            labels[start] = scc_id
            scc_id += 1
            continue
        disc[start] = low[start] = timer
        timer += 1
        on_stack[start] = True
        tarjan_stack.append(start)
        call_stack.append((start, int(indptr[start])))
        while call_stack:
            node, edge_idx = call_stack[-1]
            if edge_idx < int(indptr[node + 1]):
                call_stack[-1] = (node, edge_idx + 1)
                nxt = int(v_sorted[edge_idx])
                if disc[nxt] == -1:
                    disc[nxt] = low[nxt] = timer
                    timer += 1
                    on_stack[nxt] = True
                    tarjan_stack.append(nxt)
                    call_stack.append((nxt, int(indptr[nxt])))
                elif on_stack[nxt] and disc[nxt] < low[node]:
                    low[node] = disc[nxt]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if low[node] < low[parent]:
                        low[parent] = low[node]
                if low[node] == disc[node]:
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        labels[w] = scc_id
                        if w == node:
                            break
                    scc_id += 1
    return labels


def _reach_index(grid: WeightedTraversableGrid, cache: _SearchCache) -> "_ReachIndex | None":
    """预算"起点能不能到达终点"：强连通分量 + 缩点 DAG 可达闭包。

    为什么必须是有向的：实测 22/2000 组不可达里 21 组起终点同属一个**弱**连通域（"下得去、上不来"的单向陷阱）。
    本图缩点后跳分量边只有 51 条、闭包共 285 个条目，所以精确可达性可以预先算完，单次查询 O(1)。
    跳边必须并进图里，否则"跳上台阶才到得了"的对会被误判。
    `blocked_edges` 只会删边，所以忽略它得到的是超集 → 只可能漏判不可达，不会误判。
    """
    if cache.reach is not None or cache.reach_failed:
        return cache.reach
    cost = grid.cost
    gh, gw = cost.shape
    walk = np.isfinite(cost)
    height = grid.terrain.height if grid.terrain is not None else None
    idx = np.arange(gh * gw, dtype=np.int32).reshape(gh, gw)
    rows, cols = [], []
    for dy, dx, _s in _NEIGHBORS_8:
        ys, xs = np.nonzero(_move_ok(walk, height, dy, dx))
        rows.append(idx[ys, xs])
        cols.append(idx[ys + dy, xs + dx])
    jumps = grid.terrain.jumps if grid.terrain is not None else None
    if jumps is not None and jumps.edges:
        walk_flat = walk.reshape(-1)
        valid_j = [(int(u_j), int(v_j)) for u_j, v_j in jumps.edges if walk_flat[int(u_j)] and walk_flat[int(v_j)]]
        if valid_j:
            n_j = len(valid_j)
            rows.append(np.fromiter((u_j for u_j, _v in valid_j), dtype=np.int32, count=n_j))
            cols.append(np.fromiter((v_j for _u, v_j in valid_j), dtype=np.int32, count=n_j))
    u = np.concatenate(rows) if rows else np.empty(0, dtype=np.int32)
    v = np.concatenate(cols) if cols else np.empty(0, dtype=np.int32)
    labels = _tarjan_scc_csr(gh * gw, u, v)
    labels[~walk.reshape(-1)] = -1
    # 缩点 DAG 的边极少（本图 51 条）；万一某张图不小心很它就只做分量内部判定，宁可漏判。
    ca, cb = labels[u], labels[v]
    keep = ca != cb
    pairs = np.unique(np.stack([ca[keep], cb[keep]], axis=1), axis=0) if np.any(keep) else np.zeros((0, 2), np.int32)
    if len(pairs) > _REACH_MAX_COND_EDGES:
        cache.reach = _ReachIndex(labels, {})
        return cache.reach
    succ: dict[int, list[int]] = {}
    for a, b in pairs.tolist():
        succ.setdefault(int(a), []).append(int(b))
    closure: dict[int, frozenset[int]] = {}
    total = 0
    for s in succ:
        seen: set[int] = set()
        stack = list(succ[s])
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            stack.extend(succ.get(n, ()))
        total += len(seen)
        closure[s] = frozenset(seen)
    if total > _REACH_MAX_CLOSURE:
        closure = {}
    cache.reach = _ReachIndex(labels, closure)
    return cache.reach


def _has_flat_los(
    grid: WeightedTraversableGrid, a: tuple[int, int], b: tuple[int, int],
    blocked: set[tuple[tuple[int, int], tuple[int, int]]],
) -> bool:
    cache = _search_cache(grid)
    los, hview = cache.los, cache.height_view
    gw = grid.shape[1]
    if blocked and abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) <= 1 and (a, b) in blocked:
        return False
    cells = _supercover_cells(a, b)
    prev_h: float | None = None
    for idx, (gx, gy) in enumerate(cells):
        u = gy * gw + gx
        if not los[u]:
            return False
        if blocked and idx > 0:
            # supercover 在对角步进时会插入两个正交拐角格，需检查近邻 3 步内全部 8-邻接有向边，
            # 防止抽稀把绕开的已封禁斜边直接拉直穿回。
            for prev_i in range(max(0, idx - 3), idx):
                px_c, py_c = cells[prev_i]
                if abs(px_c - gx) <= 1 and abs(py_c - gy) <= 1 and ((px_c, py_c), (gx, gy)) in blocked:
                    return False
        # 抽稀不能跨台阶：直线每格都得在同一高程级（未知高度不断链，否则 NaN 会抛空空隙）。
        if hview is not None:
            cur_h = float(hview[u])
            if cur_h == cur_h:
                if prev_h is not None and abs(cur_h - prev_h) > WALK_STEP_TOL:
                    return False
                prev_h = cur_h
    return True


def _simplify_preserving_jumps(
    grid: WeightedTraversableGrid, cells: list[tuple[int, int]],
    blocked: set[tuple[tuple[int, int], tuple[int, int]]],
) -> list[tuple[int, int]]:
    if len(cells) <= 2:
        return cells
    pinned: set[int] = {0, len(cells) - 1}
    for i, (gx, gy) in enumerate(cells):
        if grid.jump_mask[gy, gx] > 0:
            pinned.update({max(0, i - 1), i, min(len(cells) - 1, i + 1)})
    jumps = grid.terrain.jumps if grid.terrain is not None else None
    if jumps is not None:   # 跳边两端的起跳/落点必须留下，否则抽稀会把跳变成"直接走过去"
        gw = grid.cost.shape[1]
        for i, (a, b) in enumerate(zip(cells, cells[1:])):
            if (a[1] * gw + a[0], b[1] * gw + b[0]) in jumps.edges:
                pinned.update({max(0, i - 1), i, i + 1, min(len(cells) - 1, i + 2)})
    anchors, result = sorted(pinned), [cells[0]]
    for a_i, b_i in zip(anchors, anchors[1:]):
        cur = a_i
        while cur < b_i:
            nxt = b_i
            while nxt > cur + 1 and not _has_flat_los(grid, cells[cur], cells[nxt], blocked):
                nxt -= 1
            result.append(cells[nxt])
            cur = nxt
    return result


def weighted_astar_plan(
    grid: WeightedTraversableGrid, start_xy: tuple[float, float], goal_xy: tuple[float, float],
    *, blocked_edges: Collection[tuple[tuple[int, int], tuple[int, int]]] | None = None,
    simplify: bool = True, snap_radius: int = 6,
) -> WeightedPath:
    """8 邻域无切角加权 A* 规划（支持动态 `blocked_edges` 封边与保 `jump=True` 视线抽稀）。"""
    sg = grid.nearest_walkable_cell(*grid.world_to_cell(*start_xy), max_radius=snap_radius, prefer_no_jump=False)
    gg = grid.nearest_walkable_cell(*grid.world_to_cell(*goal_xy), max_radius=snap_radius, prefer_no_jump=False)
    if sg is None or gg is None:
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)
    if sg == gg:
        wx, wy = grid.cell_to_world(*gg)
        return WeightedPath((WeightedWaypoint(wx, wy, bool(grid.jump_mask[gg[1], gg[0]]), 0.0),), 0.0, True)

    blocked = {((int(u[0]), int(u[1])), (int(v[0]), int(v[1]))) for u, v in (blocked_edges or ())}
    gh, gw = grid.cost.shape
    pw = gw + 2
    si = (sg[1] + 1) * pw + (sg[0] + 1)
    gi = (gg[1] + 1) * pw + (gg[0] + 1)
    cache = _search_cache(grid)
    if _AB_REACH:
        reach = _reach_index(grid, cache)
        if reach is not None and not reach.can_reach(sg[1] * gw + sg[0], gg[1] * gw + gg[0]):
            return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    # 封边集合按"扁平起点 -> 终点集合"预分组，未使用 `blocked_edges` 时完全跳过（常见路径零开销）。
    blocked_by_src: dict[int, set[int]] | None = None
    if blocked:
        blocked_by_src = {}
        for (ax, ay), (bx, by) in blocked:
            blocked_by_src.setdefault((ay + 1) * pw + (ax + 1), set()).add((by + 1) * pw + (bx + 1))

    g: list[float] = [_INF] * ((gh + 2) * pw)
    came: list[int] = [0] * ((gh + 2) * pw)
    closed = bytearray((gh + 2) * pw)
    g[si] = 0.0
    gx, gy = gg[0], gg[1]
    octile = _AB_OCTILE
    octile_k = _SQRT2 - 1.0
    steps = cache.steps
    walk_flat = cache.walkable
    sq_dx0, sq_dy0 = sg[0] - gx, sg[1] - gy
    heap: list[tuple[float, float, int]] = [(_octile_heur(sq_dx0, sq_dy0, octile, octile_k), 0.0, si)]
    push, pop = heapq.heappush, heapq.heappop

    while heap:
        _, cur_g, u = pop(heap)
        if closed[u]:
            continue
        if u == gi:
            break
        closed[u] = 1
        py, px = divmod(u, pw)
        bx, by = px - 1 - gx, py - 1 - gy
        near_blocked = blocked_by_src.get(u) if blocked_by_src is not None else None
        for off, dr, dc, tab in steps:
            v = u + off
            edge = tab[v]        # 表按目标格索引：值就是"从 u 沿该方向走进 v"的边代价
            if edge >= _INF or closed[v]:
                continue
            if near_blocked is not None and v in near_blocked:
                continue
            nxt_g = cur_g + edge
            if nxt_g < g[v]:
                g[v] = nxt_g
                came[v] = u
                if octile:
                    hx, hy = bx + dc, by + dr
                    hx = hx if hx >= 0 else -hx
                    hy = hy if hy >= 0 else -hy
                    h = hx + octile_k * hy if hx >= hy else hy + octile_k * hx
                else:
                    h = math.hypot(bx + dc, by + dr)
                push(heap, (nxt_g + h, nxt_g, v))
        if grid.terrain is not None and grid.terrain.jumps is not None:
            # 台阶/跨缝跳边：弹出节点后追加（游戏无耐力无冷却，可连续使用），同时复查落点当前可走性与临时封边。
            for v_idx, v_cost, _kind in grid.terrain.jumps.successors((py - 1) * gw + px - 1):
                if not walk_flat[v_idx]:
                    continue
                v = (v_idx // gw + 1) * pw + v_idx % gw + 1
                if closed[v]:
                    continue
                if near_blocked is not None and v in near_blocked:
                    continue
                nxt_g = cur_g + v_cost
                if nxt_g < g[v]:
                    g[v] = nxt_g
                    came[v] = u
                    jy, jx = divmod(v_idx, gw)
                    # 必须与邻居循环用同一个启发式，否则 f 值不可比 → A* 会给出次优代价。
                    push(heap, (nxt_g + _octile_heur(jx - gx, jy - gy, octile, octile_k), nxt_g, v))

    if g[gi] == _INF:
        return WeightedPath(waypoints=(), total_cost=float("inf"), reachable=False)

    raw_cells: list[tuple[int, int]] = []
    node = gi
    while node != si:
        raw_cells.append((node % pw - 1, node // pw - 1))
        node = came[node]
    raw_cells.append((sg[0], sg[1]))
    raw_cells.reverse()
    final_cells = _simplify_preserving_jumps(grid, raw_cells, blocked) if simplify else raw_cells

    jumps = grid.terrain.jumps if grid.terrain is not None else None

    def _takeoff(i: int) -> bool:
        """该路点是否为地形跳边的起跳点（需要按跳跃键，且不允许冲刺）。"""
        if jumps is None or i + 1 >= len(final_cells):
            return False
        (ax, ay), (bx, by) = final_cells[i], final_cells[i + 1]
        return (ay * gw + ax, by * gw + bx) in jumps.edges

    waypoints = tuple(
        WeightedWaypoint(
            round(grid.cell_to_world(gx_c, gy_c)[0], 2), round(grid.cell_to_world(gx_c, gy_c)[1], 2),
            jump=bool(grid.jump_mask[gy_c, gx_c] > 0) or _takeoff(i),
            cost=round(float(g[(gy_c + 1) * pw + gx_c + 1]), 3),
        )
        for i, (gx_c, gy_c) in enumerate(final_cells)
    )
    return WeightedPath(waypoints=waypoints, total_cost=round(float(g[gi]), 3), reachable=True)


def _octile_heur(dx: int, dy: int, octile: bool, k: float) -> float:
    """保留给外部调试用；A* 内循环里为省一次 Python 调用是内联展开的。"""
    ax = dx if dx >= 0 else -dx
    ay = dy if dy >= 0 else -dy
    if not octile:
        return math.hypot(dx, dy)
    return ax + k * ay if ax >= ay else ay + k * ax


__all__ = [
    "TERRAIN_BRIDGE", "TERRAIN_BUILDING", "TERRAIN_CLIFF_1", "TERRAIN_CLIFF_HIGH",
    "TERRAIN_FLAT", "TERRAIN_RIVER_NARROW", "TERRAIN_TREE_TRUNK", "TERRAIN_WATER_DEEP",
    "HardMaskConfig", "SEA_HEIGHT_M", "WeightedPath", "WeightedTraversableGrid", "WeightedWaypoint",
    "apply_hard_mask", "build_weighted_grid_from_panorama",
    "choose_tree_approach_point", "weighted_astar_plan",
]

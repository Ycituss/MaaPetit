"""地形代价与硬可行域：像素/高度 -> `cost`、`terrain_code`，以及"哪一格根本不能走"。

为什么单独一个文件：
1. `weighted_grid.py` 已到 800 行上限，而这里的地形分类逻辑（水面/木桥/矮崖/陡崖）
   与 A* 主体没有耦合，只是"给每格算代价"的纯数组处理，抽出来才好继续改。
2. 生产栅格的真正短板是**可行域本身错了**：29.8% 的"可走格"落在 navmesh 之外（海面/虚空），
   高度为 NaN，台阶过滤对它们无从判断。这类判据属于"地形"，不属于"搜索"。

水域判据（`.build/pathfind/TERRAIN_REPORT.md §4.2` 实测）：
    `SeaCatchingArea` 是 y≈-0.475 m 的平坦水面面片，且 `flags=1`（和普通地面同标记）→
    只看 navmesh/height/coverage 会把它当可走地面；本机 28 个 BTID 文件里 **没有 Fishing 层**，
    所以只能 `SeaCatchingArea ∪ (h <= -0.40)`：单独用层漏 131 格低洼水面，单独用高度漏高海拔水面，
    取并集对实测海面的 IoU = 98.32%（精度 95.95%、召回 100%）。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

from obsyc.agent.img_types import F32Array, MaskBool, U8Array

if TYPE_CHECKING:
    from .weighted_grid import WeightedTraversableGrid

# --------------------------------------------------------------------------------------
# 地形编码（公开 API：`weighted_grid` 会原样再导出，下游导入路径保持不变）
# --------------------------------------------------------------------------------------
TERRAIN_FLAT: int = 0
TERRAIN_BRIDGE: int = 1
TERRAIN_CLIFF_1: int = 2
TERRAIN_RIVER_NARROW: int = 3
TERRAIN_WATER_DEEP: int = 4
TERRAIN_CLIFF_HIGH: int = 5
TERRAIN_BUILDING: int = 6
TERRAIN_TREE_TRUNK: int = 7

# 海面判据阈值（实测，见模块 docstring）
SEA_HEIGHT_M: float = -0.40
NAVMESH_COVER_MIN: float = 0.45


def _apply_hazard_soft_buffer(
    cost: F32Array, jump: U8Array, tcode: U8Array,
    *, edge_cost: float = 2.8, ring2_cost: float = 1.45, corridor_cost: float = 5.0,
) -> None:
    """对紧邻不可通行障碍/陡崖/深水的 `TERRAIN_FLAT` 格施加两圈软绕行缓冲（双侧夹缝更高，绝不设 `inf` 或改桥面）。"""
    hazard = (
        (tcode == TERRAIN_CLIFF_HIGH)
        | (tcode == TERRAIN_WATER_DEEP)
        | (tcode == TERRAIN_BUILDING)
        | (tcode == TERRAIN_TREE_TRUNK)
        | (~np.isfinite(cost))
    )
    flat_ok = (tcode == TERRAIN_FLAT) & (jump == 0) & np.isfinite(cost)
    if not np.any(hazard) or not np.any(flat_ok):
        return
    hu8 = hazard.astype(np.uint8)
    near_h = (cv2.dilate(hu8, np.ones((3, 3), dtype=np.uint8)) > 0) & flat_ok
    if not np.any(near_h):
        return
    ec = max(1.0, float(edge_cost))
    r2 = max(1.0, min(ec, float(ring2_cost)))
    cc = max(ec, float(corridor_cost))
    if r2 > 1.0:
        near_h2 = (cv2.dilate(hu8, np.ones((5, 5), dtype=np.uint8)) > 0) & flat_ok & (~near_h)
        if np.any(near_h2):
            cost[near_h2] = np.maximum(cost[near_h2], r2)
    if ec > 1.0:
        cost[near_h] = np.maximum(cost[near_h], ec)
    if cc > ec:
        # 2 格内左右两侧或上下两侧同时紧邻障碍/陡崖/深水 → 窄夹缝通道，抬高软代价引导优先绕行宽阔中线。
        gh, gw = hazard.shape
        has_l, has_r, has_u, has_d = (np.zeros_like(hazard) for _ in range(4))
        for s in (1, 2):
            if gw > s:
                has_l[:, s:] |= hazard[:, :-s]
                has_r[:, :-s] |= hazard[:, s:]
            if gh > s:
                has_u[s:, :] |= hazard[:-s, :]
                has_d[:-s, :] |= hazard[s:, :]
        pinched = near_h & ((has_l & has_r) | (has_u & has_d))
        if np.any(pinched):
            cost[pinched] = np.maximum(cost[pinched], cc)


# --------------------------------------------------------------------------------------
# 硬可行域：海面 / navmesh 之外的虚空
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HardMaskConfig:
    """硬掩膜开关。默认值取"面试用"，是否上线由主控评审（会改变可行走域）。"""

    unmapped: bool = True         # 高度 NaN 且 navmesh 覆盖不足 → 不可走
    sea: bool = True              # SeaCatchingArea ∪ (h <= sea_height_m) → 不可走
    sea_height_m: float = SEA_HEIGHT_M
    coverage_min: float = NAVMESH_COVER_MIN
    keep_codes: tuple[int, ...] = (TERRAIN_BRIDGE,)   # 木桥即便跨越水面/虚空也必须保留


def _resample_mask_to(mask: MaskBool, shape: tuple[int, int]) -> MaskBool:
    """最近邻重采样（布尔掩膜用；与 `jump_edges.resample_height` 同规则，避免反向依赖）。"""
    m = np.asarray(mask)
    gh, gw = int(shape[0]), int(shape[1])
    if m.shape == (gh, gw):
        return m.astype(bool, copy=False)
    if m.ndim != 2 or m.size == 0:
        return np.zeros((gh, gw), dtype=bool)
    rows = np.clip(np.floor((np.arange(gh) + 0.5) * m.shape[0] / float(gh)).astype(np.int64), 0, m.shape[0] - 1)
    cols = np.clip(np.floor((np.arange(gw) + 0.5) * m.shape[1] / float(gw)).astype(np.int64), 0, m.shape[1] - 1)
    return m[np.ix_(rows, cols)].astype(bool)


def build_hard_mask(
    height: F32Array, *, coverage: F32Array | None = None,
    sea_layer: MaskBool | None = None, cfg: HardMaskConfig | None = None,
) -> tuple[MaskBool, MaskBool]:
    """返回 `(blocked, sea)` 两个同形布尔掩膜。

    关键细节：**不是所有 NaN 都该封**。某格高度 NaN 但 navmesh 覆盖 ≥ `coverage_min`
    （即便分辨率下这样不会出现，缩放栅格时可能出现）时仍然是可走的，必须放行。
    """
    cfg = cfg or HardMaskConfig()
    h = np.asarray(height, dtype=np.float32)
    shape = (int(h.shape[0]), int(h.shape[1]))
    finite = np.isfinite(h)
    cover = (np.ones(shape, dtype=np.float32) if coverage is None
             else np.asarray(coverage, dtype=np.float32))
    if cover.shape != shape:
        cover = _resample_mask_to(cover > cfg.coverage_min, shape).astype(np.float32)
    uncovered = ~(cover > float(cfg.coverage_min))
    blocked = np.zeros(shape, dtype=bool)
    if cfg.unmapped:
        blocked |= (~finite) & uncovered
    sea = np.zeros(shape, dtype=bool)
    if cfg.sea:
        sea |= finite & (h <= float(cfg.sea_height_m))
        if sea_layer is not None:
            # 层掩膜落在水面上的格高度是已知的（-0.475 m），所以必须靠层补上高度判据漏掉的部分。
            sea |= _resample_mask_to(sea_layer, shape)
        blocked |= sea
    return blocked, sea


def apply_hard_mask(
    grid: "WeightedTraversableGrid", height: F32Array, *,
    coverage: F32Array | None = None, sea_layer: MaskBool | None = None,
    cfg: HardMaskConfig | None = None,
) -> dict[str, int]:
    """把海面/虚空掩膜写进栅格（`cost=inf`、清 `jump_mask`、改 `terrain_code`）。

    **必须在挂 `grid.terrain` 之前调用**：跳边表是按目标栅格的可走掩膜映射的，
    先封格才能保证"永不跳进水里"。返回各类被封格数，便于上层量化告警。
    """
    cfg = cfg or HardMaskConfig()
    h = np.asarray(height, dtype=np.float32)
    if tuple(h.shape) != tuple(grid.cost.shape):
        raise ValueError(f"height {h.shape} 与栅格 {grid.cost.shape} 不一致")
    blocked, sea = build_hard_mask(h, coverage=coverage, sea_layer=sea_layer, cfg=cfg)
    keep = np.isin(grid.terrain_code, list(cfg.keep_codes))
    blocked &= ~keep
    sea &= ~keep
    unmapped = blocked & ~sea
    before = int(np.count_nonzero(np.isfinite(grid.cost)))
    grid.cost[blocked] = np.float32(np.inf)
    grid.jump_mask[blocked] = 0
    grid.terrain_code[sea] = TERRAIN_WATER_DEEP
    after = int(np.count_nonzero(np.isfinite(grid.cost)))
    counts = {
        "blocked": int(np.count_nonzero(blocked)),
        "sea": int(np.count_nonzero(sea)),
        "unmapped": int(np.count_nonzero(unmapped)),
        "walkable_before": before,
        "walkable_after": after,
    }
    grid.meta.update({"hard_mask": dict(counts), "hard_mask_cfg": {
        "unmapped": cfg.unmapped, "sea": cfg.sea,
        "sea_height_m": float(cfg.sea_height_m), "coverage_min": float(cfg.coverage_min),
    }})
    return counts


__all__ = [
    "HardMaskConfig", "NAVMESH_COVER_MIN", "SEA_HEIGHT_M",
    "TERRAIN_BRIDGE", "TERRAIN_BUILDING", "TERRAIN_CLIFF_1", "TERRAIN_CLIFF_HIGH",
    "TERRAIN_FLAT", "TERRAIN_RIVER_NARROW", "TERRAIN_TREE_TRUNK", "TERRAIN_WATER_DEEP",
    "_apply_hazard_soft_buffer", "apply_hard_mask", "build_hard_mask",
]

"""P2 瓦片仿射度规导出：把 `tile_transforms` 的 `2×2` 线性部写成局部 `J_grid`。

出处与约束（`docs/analysis/obsyc_pr54_comprehensive_review.md` §4.2 / §4.3、§6 P2）：
- 底图残余各向异性只来自**每块 `6-DOF` 仿射拼接矩阵的线性部** `A_i = M_i[:, :2]`（实测
  `±4%` 缩放 / `±3.5%` 剪切）与全局双轴比例 `diag(1.0, y_speed_scale)`；
- **严禁**对球面重映射 LUT 的 `(λ, φ)` 求解析雅可比——那会把广场中心已实测 `1:1` 的
  东西/南北像素速度反向乘回 `0.73`（同文档 §4.2 第 3/4 条），故本模块完全不读 `unwarp`；
- `SE(2)` 全局平差装不下尺度/剪切，尺度矛盾被摊进平移与小转角残差，所以度规一律取自精配后的
  `A_i`，而不是重算一次拼接或把 `6-DOF` 收紧成 3/4-DOF（那会牺牲河流/木桥接缝质量）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from obsyc.agent.img_types import Frame

METRIC_JACOBIAN_KEY = "metric_jacobian"
METRIC_NPZ_NAME = "metric_field.npz"
_METRIC_NPZ_ARRAY_KEY = "J_grid"


def _tile_matrices(meta: dict[str, Any] | None) -> list[Frame]:
    """按 `tile_transforms` 键序取出合法 `2×3` 矩阵（键为瓦片索引，值为 tile→pano 变换）。"""
    if not isinstance(meta, dict):
        return []
    raw = meta.get("tile_transforms")
    if not isinstance(raw, dict):
        return []
    out: list[tuple[int, Frame]] = []
    for key, val in raw.items():
        try:
            idx, mat = int(key), np.asarray(val, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if mat.shape[:2] != (2, 3) or not bool(np.all(np.isfinite(mat))):
            continue
        out.append((idx, mat[:2, :3]))
    out.sort(key=lambda item: item[0])
    return [m for _, m in out]


def _rot2(deg: float) -> Frame:
    rad = float(np.radians(float(deg)))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _root_rotation_deg(mats: list[Frame]) -> float:
    """取转角最接近 `0°` 的瓦片为根（全局平差以根瓦片锚定 `0°`），其转角即待剔除的整体旋转。"""
    best_deg, best_abs = 0.0, float("inf")
    for mat in mats:
        deg = float(np.degrees(np.arctan2(float(mat[1, 0]), float(mat[0, 0]))))
        if abs(deg) < best_abs:
            best_deg, best_abs = deg, abs(deg)
    return best_deg


def _owner_map(
    mats: list[Frame], xs: Frame, ys_px: Frame, tile_w: float, tile_h: float,
) -> Frame:
    """每格中心归属「覆盖矩形内含该点」的最近瓦片中心；无覆盖处为 `-1`（调用方回退单位阵）。"""
    gw, gh = int(xs.size), int(ys_px.size)
    best_d2 = np.full((gh, gw), np.inf, dtype=np.float64)
    owner = np.full((gh, gw), -1, dtype=np.int32)
    for idx, mat in enumerate(mats):
        quad = np.array([
            mat @ np.array([0.0, 0.0, 1.0]), mat @ np.array([tile_w, 0.0, 1.0]),
            mat @ np.array([tile_w, tile_h, 1.0]), mat @ np.array([0.0, tile_h, 1.0]),
        ], dtype=np.float64)
        # 四边形是仿射变换后的矩形（必为平行四边形），按有向面积符号统一判定内外。
        area2 = float(sum(quad[k, 0] * quad[(k + 1) % 4, 1] - quad[(k + 1) % 4, 0] * quad[k, 1] for k in range(4)))
        inside = np.ones((gh, gw), dtype=bool)
        for k in range(4):
            p0, p1 = quad[k], quad[(k + 1) % 4]
            ex, ey = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            # 叉积归一化为带符号像素距离，边界上给 0.5px 容差以容忍相邻瓦片共边处的浮点误差。
            dist = ((ex * (ys_px[:, None] - p0[1]) - ey * (xs[None, :] - p0[0])) / max(1e-9, float(np.hypot(ex, ey))))
            inside &= (dist >= -0.5) if area2 >= 0.0 else (dist <= 0.5)
        center = mat @ np.array([tile_w * 0.5, tile_h * 0.5, 1.0], dtype=np.float64)
        d2 = (xs[None, :] - float(center[0])) ** 2 + (ys_px[:, None] - float(center[1])) ** 2
        take = inside & (d2 < best_d2)
        if not np.any(take):
            continue
        best_d2[take] = d2[take]
        owner[take] = idx
    return owner


def build_metric_jacobian_grid(
    meta: dict[str, Any] | None, grid_w: int, grid_h: int, *, y_speed_scale: float | None = None,
) -> Frame:
    """返回 `(grid_h, grid_w, 2, 2)` 的 `J`：图面像素步长 = `J @ [d_east, d_north]`。

    - 每个栅格中心按 pano 像素 `((col+0.5)*res, (row+0.5)*res)`（`origin_px=(0,0)` 口径）
      归属**最近瓦片中心**的主导瓦片，取其线性部 `A_i`，
      左乘根瓦片逆旋转 `R(-θ_root)` 去掉拼接整体旋转（规范自由度）；
    - 无任何瓦片覆盖处保留单位阵（仍叠加 `y_speed_scale`）；
    - 最后右乘 `diag(1.0, y_speed_scale)`，故「单瓦片 + 无旋转」输入的结果恒为 `diag(1, y_speed_scale)`。
      底图 `+y` 朝南，`d_north` 的符号翻转由消费方 `MetricField.from_metric` 负责（与 P1 对角模式一致）。
    """
    gw, gh = max(1, int(grid_w)), max(1, int(grid_h))
    md: dict[str, Any] = meta if isinstance(meta, dict) else {}
    raw_ys = md.get("y_speed_scale", 1.0) if y_speed_scale is None else y_speed_scale
    try:
        ys = float(raw_ys)
    except (TypeError, ValueError):
        ys = 1.0
    if not np.isfinite(ys) or ys <= 0.0:
        ys = 1.0
    grid = np.zeros((gh, gw, 2, 2), dtype=np.float64)
    grid[..., 0, 0] = 1.0
    grid[..., 1, 1] = 1.0
    mats = _tile_matrices(md)
    tile_w, tile_h = float(md.get("tile_w") or 0.0), float(md.get("tile_h") or 0.0)
    pano_w, pano_h = float(md.get("canvas_w") or 0.0), float(md.get("canvas_h") or 0.0)
    if mats and min(tile_w, tile_h, pano_w, pano_h) >= 8.0:
        xs = (np.arange(gw, dtype=np.float64) + 0.5) * (pano_w / float(gw))
        ys_px = (np.arange(gh, dtype=np.float64) + 0.5) * (pano_h / float(gh))
        owner = _owner_map(mats, xs, ys_px, tile_w, tile_h)
        r_root_t = _rot2(-_root_rotation_deg(mats))
        for idx, mat in enumerate(mats):
            sel = owner == idx
            if np.any(sel):
                grid[sel] = r_root_t @ mat[:, :2]
    return (grid @ np.diag(np.array([1.0, ys], dtype=np.float64))).astype(np.float32)


def metric_jacobian_to_meta(j_grid: Frame) -> dict[str, Any]:
    """序列化为可 JSON 落盘的 `{"w","h","data"}`（`data` 为按格行展开的 `[a,b,c,d]`；全尺寸栅格建议改走 npz，JSON 约 5MB）。"""
    arr = np.asarray(j_grid, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[2:] != (2, 2):
        raise ValueError(f"J_grid must be (h, w, 2, 2), got {arr.shape}")
    return {"w": int(arr.shape[1]), "h": int(arr.shape[0]), "data": np.round(arr.reshape(-1, 4), 6).tolist()}


def metric_jacobian_from_meta(meta: dict[str, Any] | None) -> Frame | None:
    """从 `meta["metric_jacobian"]` 还原 `J_grid`；缺字段/形状不合法时返回 `None`（消费方回退对角）。"""
    if not isinstance(meta, dict):
        return None
    raw = meta.get(METRIC_JACOBIAN_KEY)
    if not isinstance(raw, dict):
        return None
    try:
        gw, gh = int(raw["w"]), int(raw["h"])
        data = np.asarray(raw["data"], dtype=np.float32)
    except (KeyError, TypeError, ValueError):
        return None
    if gw <= 0 or gh <= 0 or data.shape != (gh * gw, 4) or not bool(np.all(np.isfinite(data))):
        return None
    return data.reshape(gh, gw, 2, 2)


def save_metric_jacobian_npz(path: str | Path, j_grid: Frame) -> bool:
    """把 `J_grid` 写入 `metric_field.npz`（离线导出与缓存复用入口）。"""
    arr = np.asarray(j_grid, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[2:] != (2, 2):
        return False
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            np.savez_compressed(fh, **{_METRIC_NPZ_ARRAY_KEY: arr})
        return True
    except (OSError, ValueError):
        return False


def load_metric_jacobian_npz(path: str | Path, grid_w: int, grid_h: int) -> Frame | None:
    """读取 `metric_field.npz`；尺寸与当前栅格不符（重建图后旧缓存）时返回 `None`。"""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        with np.load(target) as npz:
            arr = np.asarray(npz[_METRIC_NPZ_ARRAY_KEY], dtype=np.float32)
    except (OSError, KeyError, ValueError):
        return None
    if arr.shape != (int(grid_h), int(grid_w), 2, 2) or not bool(np.all(np.isfinite(arr))):
        return None
    return arr


def load_or_build(
    meta: dict[str, Any] | None, grid_w: int, grid_h: int, *, npz_path: str | Path | None = None,
    y_speed_scale: float | None = None, attach: bool = True,
) -> Frame:
    """优先复用 `meta["metric_jacobian"]` / `metric_field.npz`，缺失或尺寸不符才重建并回写。

    `attach=True` 且传入 `meta` 字典时顺带写入 `meta["metric_jacobian"]`，供 Wave 2 的
    `MetricField.from_meta` 直接消费。
    """
    cached = metric_jacobian_from_meta(meta)
    if cached is not None and cached.shape[:2] == (int(grid_h), int(grid_w)):
        return cached
    if npz_path is not None:
        stored = load_metric_jacobian_npz(npz_path, grid_w, grid_h)
        if stored is not None:
            if attach and isinstance(meta, dict):
                meta[METRIC_JACOBIAN_KEY] = metric_jacobian_to_meta(stored)
            return stored
    built = build_metric_jacobian_grid(meta, grid_w, grid_h, y_speed_scale=y_speed_scale)
    if npz_path is not None:
        save_metric_jacobian_npz(npz_path, built)
    if attach and isinstance(meta, dict):
        meta[METRIC_JACOBIAN_KEY] = metric_jacobian_to_meta(built)
    return built


__all__ = [
    "METRIC_JACOBIAN_KEY",
    "METRIC_NPZ_NAME",
    "build_metric_jacobian_grid",
    "load_metric_jacobian_npz",
    "load_or_build",
    "metric_jacobian_from_meta",
    "metric_jacobian_to_meta",
    "save_metric_jacobian_npz",
]

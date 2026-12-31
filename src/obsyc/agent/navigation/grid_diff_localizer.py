"""二阶段 M 图定位、16×16 加载网格开关差分与 27° 高台视差补偿。

整合定位核心：
1. `MapZoomReader`：左侧黄色滑块平顶边映射到 `[0, 1]`，连续 2 帧确认 Min (`<=0.05`) / Max (`>=0.95`)；
2. `AtlasRegistration`：单尺度三级配准（均值遮蔽名牌 RGB -> `0.55*RGB + 0.45*SobelGradMag` 抗昼夜 ->
   16×16 加载网格开关帧差分锁死亚块偏移并在稀疏 16 格周期候选 chunk 上枚举打分、惩罚不可站立海洋格 `-0.18`、
   先验窗口施加 `-0.08 * distRatio^2` 距离偏好）；
3. 27° 斜视角高台视差补偿（`ELEVATION_PARALLAX_CELLS_PER_LAYER = 0.765` 格/层）；
4. `GridDiffCalibrator`：实现 `PlayerPositionCalibrator` 协议并接入 `positioning.py` 校准器注册表。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.img_types import Frame
from obsyc.agent.task_control import TaskStopped

from .coordinates import IslandCoordinateMapper
from .game_cache_map import check_existing_cache_account, is_synthetic_cache_pano, resolve_active_cache_uid
from .island_cache import IslandCacheStore, load_player_name
from .map_player_locator import (
    MapPlayerLocateState,
    angle_to_cardinal8,
    locate_map_player,
    locate_player_on_map_closed_loop,
    vertical_scale_of,
)
from .map_session import close_map_safe, is_map_visible, open_map as open_map_session
from .map_zoom import (
    MapZoomEndpoint,
    MapZoomReader,
    MapZoomReading,
    Uv,
    UvRect,
    _try_pixel_rect,
)
from .models import GameWindowClosed, PlayerPosition3D
from .action_guard import ReversibleActionGuard
from .terrain_cost import (
    TERRAIN_BUILDING,
    TERRAIN_CLIFF_1,
    TERRAIN_RIVER_NARROW,
    TERRAIN_WATER_DEEP,
)

# 27° 斜视角高台视差系数（BPP 兼容基准常数；零拼图实机回归值见 PHASE_LOCK_PARALLAX_CELLS_PER_LAYER）。
ELEVATION_PARALLAX_CELLS_PER_LAYER: float = 0.765
# 实机 16×16 绿线零全景相位锁回归标定值（格/0.6m 层）。
PHASE_LOCK_PARALLAX_CELLS_PER_LAYER: float = 0.883
# 实机四正交朝向（N/E/S/W）标定：角色铭牌中心在屏幕空间严格位于脚底正上方 2.553±0.0014 格（±0.84 mm），
# 360° 完全不受橙色箭头公转半径与 PCA 翻转影响。
# 铭牌中心相对角色脚底的屏幕空间 2D Billboard 纵向偏置（归一化帧高，720p 下约 43.1 px）。
# 实机跨 300px 纵屏标定（y_norm=0.26 与 0.68）证实：直接将 (plate_cx, plate_cy + dy_px)
# 经 PerspectiveGridFit 透视投影且 row_offset_cells=0.0，可将全屏透视畸变从 ±29 cm 压至 ±2.5 cm。
PHASE_LOCK_NAMEPLATE_FOOT_DY_NORM: float = 43.1 / 720.0
PHASE_LOCK_NAMEPLATE_ROW_OFFSET_CELLS: float = 2.553


class LocalizationError(ValueError):
    """定位配准失败异常（携带结构化原因码便于上层分级回退）。"""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = str(reason)


@dataclass(frozen=True, slots=True)
class GridPoint:
    """连续岛屿网格坐标 `(col, row)`（col 向东增，row 向南增）。"""

    col: float
    row: float


@dataclass(frozen=True, slots=True)
class AtlasMeta:
    """底图全景尺度元信息（用于单尺度投影与格坐标换算）。"""

    pixels_per_cell: float
    grid_at_pixel_zero: GridPoint = GridPoint(0.0, 0.0)
    width_cells: float | None = None
    height_cells: float | None = None


@dataclass(frozen=True, slots=True)
class MaxZoomProjection:
    """面向特定视口分辨率的单尺度最大缩放投影参数（绝不枚举多尺度盲搜）。"""

    viewport_width: int
    viewport_height: int
    projection_id: str
    atlas_pixels_per_screen_width: float
    atlas_pixels_per_screen_height: float
    scale_y_ratio: float = 1.0

    def matches_viewport(self, width: int, height: int) -> bool:
        return (
            self.viewport_width == int(width)
            and self.viewport_height == int(height)
            and math.isfinite(self.atlas_pixels_per_screen_width)
            and self.atlas_pixels_per_screen_width > 0.0
            and math.isfinite(self.atlas_pixels_per_screen_height)
            and self.atlas_pixels_per_screen_height > 0.0
        )


@dataclass(frozen=True, slots=True)
class MapSearchBounds:
    """由平移里程计推导的物理象限搜索约束（保留中轴重叠缓冲带防误剪）。"""

    min_col: float
    max_col: float
    min_row: float
    max_row: float
    coarse_center: GridPoint | None = None
    quadrant_label: str | None = None

    @property
    def is_valid(self) -> bool:
        return (
            math.isfinite(self.min_col)
            and math.isfinite(self.max_col)
            and math.isfinite(self.min_row)
            and math.isfinite(self.max_row)
            and self.max_col > self.min_col
            and self.max_row > self.min_row
        )

    def is_constrained(self, width_cells: float, height_cells: float) -> bool:
        return self.is_valid and (
            self.min_col > 0.5
            or self.max_col < width_cells - 0.5
            or self.min_row > 0.5
            or self.max_row < height_cells - 0.5
        )

    def contains(self, col: float, row: float) -> bool:
        return self.min_col <= col <= self.max_col and self.min_row <= row <= self.max_row


@dataclass(frozen=True, slots=True)
class PerspectiveGridFit:
    """由同视点加载网格开关帧差拟合的 16×16 区块局部透视模型。"""

    col0: float
    col_span: float
    x0_intercept_norm: float
    x0_slope_per_y_norm: float
    x1_intercept_norm: float
    x1_slope_per_y_norm: float
    row0: float
    row1: float
    y0_norm: float
    y1_norm: float

    def project(self, anchor_uv: Uv) -> GridPoint:
        ax, ay = float(anchor_uv[0]), float(anchor_uv[1])
        x0 = self.x0_intercept_norm + self.x0_slope_per_y_norm * ay
        x1 = self.x1_intercept_norm + self.x1_slope_per_y_norm * ay
        p_at_y = (x1 - x0) / self.col_span
        x0_y1 = self.x0_intercept_norm + self.x0_slope_per_y_norm * self.y1_norm
        x1_y1 = self.x1_intercept_norm + self.x1_slope_per_y_norm * self.y1_norm
        p_at_y1 = (x1_y1 - x0_y1) / self.col_span
        if (
            not math.isfinite(p_at_y)
            or abs(p_at_y) < 1e-9
            or abs(self.y1_norm - self.y0_norm) < 1e-9
        ):
            raise LocalizationError("projection_missing", "Degenerate perspective grid fit.")
        col = self.col0 + (ax - x0) / p_at_y
        row = self.row0 + (self.row1 - self.row0) * ((ay - self.y0_norm) / (self.y1_norm - self.y0_norm)) * (
            p_at_y1 / p_at_y
        )
        return GridPoint(col=float(col), row=float(row))


@dataclass(frozen=True, slots=True)
class GridDiffLines:
    """从 `(plain, grid)` 帧差中提取的相邻 16 格绿色区块线几何参数（归一化坐标）。"""

    x0_intercept_norm: float
    x0_slope_per_y_norm: float
    x1_intercept_norm: float
    x1_slope_per_y_norm: float
    y0_norm: float
    y1_norm: float


@dataclass(frozen=True, slots=True)
class RegistrationResult:
    """单尺度底图配准输出。"""

    point: GridPoint
    score: float
    second_peak_margin: float
    error_cells: float
    used_perspective_grid: bool
    stage: Literal["rgb", "rgb_grad_fused", "grid_diff", "phase_lock", "cold_phase_lock"] = "rgb"


# ---------------------------------------------------------------------------
# 1. 27° 斜视角高台视差补偿
# ---------------------------------------------------------------------------


def elevation_tier_to_parallax_layer(tier: int | None) -> int | None:
    """将 `coordinates.py` 1-based 陆地 `elevation_tier`（海面=0, 平地=1, 一层高台=2+）转为 0-based 视差层号。"""
    if tier is None:
        return None
    return max(0, int(tier) - 1)


def apply_elevation_parallax(col: float, row: float, layer: int | float) -> GridPoint:
    """将正交地面先验投影到 27° 斜视角 M 图全景坐标：高台向北（row 减小）偏移 `0.765 * layer` 格。"""
    eff_layer = max(0.0, float(layer))
    return GridPoint(col=float(col), row=float(row) - eff_layer * ELEVATION_PARALLAX_CELLS_PER_LAYER)


def remove_elevation_parallax(col: float, row: float, layer: int | float) -> GridPoint:
    """将 27° 斜视角 M 图配准结果还原为正交地面网格坐标：向南（row 增大）补偿 `0.765 * layer` 格。"""
    eff_layer = max(0.0, float(layer))
    return GridPoint(col=float(col), row=float(row) + eff_layer * ELEVATION_PARALLAX_CELLS_PER_LAYER)


def resolve_with_elevation_parallax(
    raw_point: GridPoint,
    *,
    layer_at: Callable[[int, int], int | None] | None = None,
    used_perspective_grid: bool = False,
    prior: GridPoint | None = None,
    grid_height: int | None = None,
    is_cliff_at: Callable[[int, int], bool] | None = None,
) -> tuple[GridPoint, int | None]:
    """根据配准点所在地形高度层执行 27° 斜视角高台视差南移还原（含北崖缘自动抬升）。"""
    if layer_at is None:
        return (raw_point, None)
    raw_col = int(round(raw_point.col))
    raw_row = int(round(raw_point.row))
    raw_layer = layer_at(raw_col, raw_row)
    if used_perspective_grid or raw_layer is None:
        return (raw_point, raw_layer)

    # 若高台北缘因斜视投影落入紧邻的不可站立崖壁格，尝试向南抬升回对应可站立高台层。
    if is_cliff_at is not None and is_cliff_at(raw_col, raw_row):
        for cand_layer in (3, 2, 1):
            lifted = remove_elevation_parallax(raw_point.col, raw_point.row, cand_layer)
            l_row = int(round(lifted.row))
            if grid_height is not None and not (0 <= l_row < grid_height):
                continue
            if layer_at(raw_col, l_row) == cand_layer and not is_cliff_at(raw_col, l_row):
                return (lifted, cand_layer)

    # 先验已位于高台且配准落点被向北推到崖下 0 层时，按先验所在层数做南移抬升校验。
    if raw_layer == 0 and prior is not None and prior.row > raw_point.row + 0.8:
        p_layer = layer_at(int(round(prior.col)), int(round(prior.row)))
        if p_layer is not None and p_layer > 0:
            lifted = remove_elevation_parallax(raw_point.col, raw_point.row, p_layer)
            l_row = int(round(lifted.row))
            if (grid_height is None or 0 <= l_row < grid_height) and layer_at(raw_col, l_row) == p_layer:
                return (lifted, p_layer)

    if raw_layer <= 0:
        return (raw_point, raw_layer)

    shifted = remove_elevation_parallax(raw_point.col, raw_point.row, raw_layer)
    s_row = int(round(shifted.row))
    if grid_height is not None and not (0 <= s_row < grid_height):
        return (raw_point, raw_layer)
    shifted_layer = layer_at(raw_col, s_row)
    if shifted_layer is not None and shifted_layer >= raw_layer:
        return (shifted, shifted_layer)
    return (raw_point, raw_layer)


# ---------------------------------------------------------------------------
# 3. AtlasRegistration：单尺度三级配准 + 16×16 加载网格开关差分
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _GridChunkCandidate:
    kx: int
    ky: int
    col: float
    row: float
    rgb: float
    grad: float
    fused: float
    rank: float
    dist_to_prior: float


def extract_green_grid_perspective_fit(
    plain_bgr: Frame,
    grid_bgr: Frame,
    *,
    chunk_cells: int = 16,
    horizontal_scale: float = 1.0,
    vertical_scale: float = 1.0,
    anchor_uv: Uv | None = None,
) -> PerspectiveGridFit | None:
    """从同视点 `(plain, grid)` 开关帧差分中提取全分辨率亚像素 16×16 绿色加载网格透视晶格。

    抗昼夜光照、积雪、植被与建筑遮挡：静物背景在 `grid - plain` 中严格相消，仅保留绿色区块线。
    `horizontal_scale` / `vertical_scale` 用于兼容 21:9 超宽与 16:10 全屏归一化画面。
    """
    if plain_bgr.size == 0 or grid_bgr.size == 0 or plain_bgr.shape != grid_bgr.shape:
        return None
    fh, fw = int(plain_bgr.shape[0]), int(plain_bgr.shape[1])
    if fh < 240 or fw < 320:
        return None
    d = grid_bgr.astype(np.float32) - plain_bgr.astype(np.float32)
    g_sig = np.maximum(0.0, d[:, :, 1] - 0.5 * (d[:, :, 0] + d[:, :, 2]))
    y_top, y_bot = int(round(fh * 0.076)), int(round(fh * 0.743))
    x_l, x_r = int(round(fw * 0.090)), int(round(fw * 0.973))
    roi = np.zeros_like(g_sig)
    roi[y_top:y_bot, x_l:x_r] = g_sig[y_top:y_bot, x_l:x_r]
    # 屏蔽右上角网格开关按钮区域
    roi[y_top : int(round(fh * 0.132)), int(round(fw * 0.742)) : x_r] = 0.0

    # 1. 水平绿线亚像素峰拟合
    y_prof = roi[y_top:y_bot, int(round(fw * 0.10)) : int(round(fw * 0.96))].mean(axis=1)
    y_thr = max(0.35, float(np.median(y_prof)) * 4.0)
    y_peaks: list[tuple[float, float]] = []
    for i in range(6, len(y_prof) - 6):
        if y_prof[i] > y_thr and y_prof[i] == float(y_prof[i - 6 : i + 7].max()):
            a, b, c = float(y_prof[i - 1]), float(y_prof[i]), float(y_prof[i + 1])
            denom = a - 2.0 * b + c
            sub = 0.5 * (a - c) / denom if abs(denom) > 1e-9 else 0.0
            y_peaks.append((float(y_top + i) + sub, b))
    y_peaks.sort(key=lambda t: t[0])
    merged_y: list[tuple[float, float]] = []
    for yv, st in y_peaks:
        if merged_y and abs(yv - merged_y[-1][0]) < max(16.0, fh * 0.032):
            if st > merged_y[-1][1]:
                merged_y[-1] = (yv, st)
        else:
            merged_y.append((yv, st))

    # 2. 五条水平带跨带聚类拟合透视斜竖线 x(y) = intercept + slope * y
    band_edges = np.linspace(y_top + int(fh * 0.02), y_bot - int(fh * 0.02), 6).astype(int)
    mid_y_ref = 0.5 * (y_top + y_bot)
    tracks: list[list[tuple[float, float, float]]] = []
    for bi in range(5):
        by0, by1 = int(band_edges[bi]), int(band_edges[bi + 1])
        if by1 <= by0 + 4:
            continue
        ymid = 0.5 * (by0 + by1)
        xp = roi[by0:by1, x_l:x_r].mean(axis=0)
        thr = max(0.35, float(np.median(xp)) * 4.0)
        pts: list[tuple[float, float]] = []
        for i in range(12, len(xp) - 12):
            if xp[i] > thr and xp[i] == float(xp[i - 12 : i + 13].max()):
                a, b, c = float(xp[i - 1]), float(xp[i]), float(xp[i + 1])
                denom = a - 2.0 * b + c
                sub = 0.5 * (a - c) / denom if abs(denom) > 1e-9 else 0.0
                pts.append((float(x_l + i) + sub, b))
        if pts:
            mxs = max(p[1] for p in pts)
            pts = [p for p in pts if p[1] >= max(1.0, mxs * 0.28)]
        for xv, st in pts:
            best_t: list[tuple[float, float, float]] | None = None
            best_dx = max(16.0, fw * 0.018)
            for t in tracks:
                last_y, last_x, _ = t[-1]
                lim = max(14.0, 0.14 * abs(ymid - last_y))
                if abs(xv - last_x) <= lim and abs(xv - last_x) < best_dx:
                    best_dx = abs(xv - last_x)
                    best_t = t
            if best_t is not None:
                best_t.append((ymid, xv, st))
            else:
                tracks.append([(ymid, xv, st)])

    vlines: list[tuple[float, float, float, float]] = []
    for t in tracks:
        if len(t) < 3:
            continue
        ys_t = np.array([p[0] for p in t], dtype=np.float64)
        xs_t = np.array([p[1] for p in t], dtype=np.float64)
        ws_t = np.array([p[2] for p in t], dtype=np.float64)
        W = np.diag(ws_t)
        A = np.vstack([np.ones_like(ys_t), ys_t]).T
        coef = np.linalg.lstsq(W @ A, W @ xs_t, rcond=None)[0]
        a_px, b_px = float(coef[0]), float(coef[1])
        vlines.append((a_px + b_px * mid_y_ref, a_px / fw, b_px * fh / fw, float(ws_t.sum())))
    vlines.sort(key=lambda t: t[0])
    if len(vlines) < 2:
        return None

    hs = max(0.35, min(1.5, float(horizontal_scale)))
    vs = max(0.5, min(1.0, float(vertical_scale))) if math.isfinite(float(vertical_scale)) else 1.0
    ref_w = (fh / vs) * (16.0 / 9.0) * hs
    min_dx, max_dx = ref_w * 0.165, ref_w * 0.245
    ax_px = (float(anchor_uv[0]) * fw) if anchor_uv is not None else (fw * 0.50)
    ay_px = (float(anchor_uv[1]) * fh) if anchor_uv is not None else (fh * 0.43)
    ay_norm = ay_px / float(fh)

    def _vline_x_at_anchor(vl: tuple[float, float, float, float]) -> float:
        return (vl[1] + vl[2] * ay_norm) * fw

    # 优先挑选严格包住 anchor_uv 的紧邻 16 格竖线对（消除跨区块梯形斜率外推导致的 70~130 cm 失真）。
    best_pair: tuple[tuple[float, float, float, float], tuple[float, float, float, float]] | None = None
    best_key: tuple[int, float, float] | None = None
    for i in range(len(vlines)):
        xi_a = _vline_x_at_anchor(vlines[i])
        for j in range(i + 1, len(vlines)):
            xj_a = _vline_x_at_anchor(vlines[j])
            dx_mid = vlines[j][0] - vlines[i][0]
            dx_a = xj_a - xi_a
            if min_dx <= dx_mid <= max_dx and min_dx * 0.85 <= dx_a <= max_dx * 1.15:
                brackets = 1 if (xi_a - 2.0 <= ax_px <= xj_a + 2.0) else 0
                dist_anchor = abs(0.5 * (xi_a + xj_a) - ax_px)
                strength = vlines[i][3] + vlines[j][3]
                cand_key = (brackets, -dist_anchor, strength)
                if best_key is None or cand_key > best_key:
                    best_key = cand_key
                    best_pair = (vlines[i], vlines[j])
    if best_pair is None:
        return None
    vl0, vl1 = best_pair
    x_step_px = vl1[0] - vl0[0]

    min_dy, max_dy = fh * 0.25, fh * 0.40
    # 同样优先挑选严格包住 anchor_y 的紧邻 16 格横线对，其次选距 anchor_y 最近的合法对。
    y_pair: tuple[float, float] | None = None
    best_y_key: tuple[int, float] | None = None
    for i in range(len(merged_y)):
        yi = merged_y[i][0]
        for j in range(i + 1, len(merged_y)):
            yj = merged_y[j][0]
            dy = yj - yi
            if min_dy <= dy <= max_dy:
                brackets_y = 1 if (yi - 2.0 <= ay_px <= yj + 2.0) else 0
                dist_y = abs(0.5 * (yi + yj) - ay_px)
                cand_yk = (brackets_y, -dist_y)
                if best_y_key is None or cand_yk > best_y_key:
                    best_y_key = cand_yk
                    y_pair = (yi, yj)
    if y_pair is None:
        if not merged_y:
            return None
        y_main = min(merged_y, key=lambda t: abs(t[0] - ay_px))[0]
        est_dy = (x_step_px * vs / hs) * 0.895
        y_pair = (y_main, y_main + est_dy) if ay_px >= y_main else (y_main - est_dy, y_main)

    return PerspectiveGridFit(
        col0=0.0,
        col_span=float(chunk_cells),
        x0_intercept_norm=vl0[1],
        x0_slope_per_y_norm=vl0[2],
        x1_intercept_norm=vl1[1],
        x1_slope_per_y_norm=vl1[2],
        row0=0.0,
        row1=float(chunk_cells),
        y0_norm=y_pair[0] / fh,
        y1_norm=y_pair[1] / fh,
    )


def resolve_phase_lock_without_atlas(
    plain_bgr: Frame,
    grid_bgr: Frame,
    anchor_uv: Uv,
    *,
    prior_cell: GridPoint,
    world_grid: Any,
    elevation_m: float = 0.0,
    parallax_cells_per_layer: float = PHASE_LOCK_PARALLAX_CELLS_PER_LAYER,
    row_offset_cells: float = 1.0,
    horizontal_scale: float = 1.0,
    vertical_scale: float = 1.0,
) -> RegistrationResult | None:
    """零全景底图 16×16 绿线相位锁：在先验误差 < ±8 格（±4.8 m）内直接反演连续 `WorldGrid` 坐标。"""
    fit = extract_green_grid_perspective_fit(
        plain_bgr,
        grid_bgr,
        horizontal_scale=horizontal_scale,
        vertical_scale=vertical_scale,
        anchor_uv=anchor_uv,
    )
    if fit is None:
        return None
    try:
        rel = fit.project(anchor_uv)
    except LocalizationError:
        return None
    if not (math.isfinite(rel.col) and math.isfinite(rel.row)):
        return None
    u, v = world_grid.green_grid_phase_to_continuous(
        rel.col,
        rel.row,
        prior_u=float(prior_cell.col),
        prior_v=float(prior_cell.row),
        elevation_m=float(elevation_m),
        parallax_cells_per_layer=float(parallax_cells_per_layer),
        row_offset_cells=float(row_offset_cells),
    )
    if not (0.0 <= u <= float(world_grid.width) and 0.0 <= v <= float(world_grid.height)):
        return None
    return RegistrationResult(
        point=GridPoint(col=u, row=v),
        score=0.96,
        second_peak_margin=1.0,
        error_cells=0.10,
        used_perspective_grid=True,
        stage="phase_lock",
    )


def _segment_map_land_mask(bgr: Frame) -> NDArray[np.float32]:
    """跨昼夜/雪季提取 M 图实景陆地掩码（1.0=陆地/沙滩/雪地/广场，0.0=海洋/河流）。

    物理不变量：游戏真海面与河道为高饱和青蓝色（H∈[82..132], S>=82, B-R>=28, G-R>=14），
    显式排除森林绿树（H=73..81, S~45, B-R~12）与纯白雪地冷蓝阴影（S~40..75, G≈R），
    避免纯内陆雪地/绿植误判为海面。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    is_turquoise_water = (h_ch >= 82) & (h_ch <= 128) & (s_ch >= 82) & (b >= r + 28) & (g >= r + 14)
    is_deep_sea = (h_ch >= 84) & (h_ch <= 132) & (s_ch >= 62) & (v_ch < 135) & (b >= r + 24) & (g >= r + 12)
    return np.where(is_turquoise_water | is_deep_sea, 0.0, 1.0).astype(np.float32)


def _refine_nameplate_subpixel_center(frame_bgr: Frame, plate_bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    """还原深描边+亮字芯铭牌的完整外接字形框，返回与绿线峰坐标一致的 0-indexed 像素中心 `(cx, cy)`。

    相比仅用原检出框中心或亮度加权质心，同时消除三类误差：
    1. 雪地局部框裁掉顶行/底行（如 11px 缺顶 5px -> 16px 全框）导致的 15~20 cm 纵偏；
    2. 汉字左右笔画墨量不对称导致的 10~15 cm 横向重心偏移（改用完整字形左右外缘中点）；
    3. `px + pw * 0.5` 与 0-indexed 像素中心 `(x_lo + x_hi) * 0.5` 之间的 0.5 px（1.9 cm）围栏偏置。
    """
    px, py, pw, ph = plate_bbox
    fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    cx_def = float(px) + float(max(1, pw) - 1) * 0.5
    cy_def = float(py) + float(max(1, ph) - 1) * 0.5
    if fh < 64 or fw < 64 or pw <= 2 or ph <= 2:
        return (cx_def, cy_def)

    scale720 = float(fh) / 720.0
    # 横向按同基线字形连通扩搜，可将雪地仅检出 1 个尾字的残片（如 15×13）完整还原为全铭牌（如 66×16），
    # 遇 >7px 空白字间距即止，避免吞并远处的树影或建筑边。
    pad_x = max(60, int(round(80.0 * scale720))) if pw < int(round(48.0 * scale720)) else max(6, int(round(8.0 * scale720)))
    pad_y = max(8, int(round(10.0 * scale720)))
    x0 = max(0, int(px) - pad_x)
    x1 = min(fw, int(px + pw) + pad_x)
    y0 = max(0, int(py) - pad_y)
    y1 = min(fh, int(py + ph) + pad_y)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return (cx_def, cy_def)

    patch = frame_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    # 用原检测框内亮度分布自适应区分亮白字芯与深棕描边，兼容昼间雪地、黄昏与深色水草背景
    ix0, ix1 = max(0, int(px) - x0), min(gray.shape[1], int(px + pw) - x0)
    iy0, iy1 = max(0, int(py) - y0), min(gray.shape[0], int(py + ph) - y0)
    inner = gray[iy0:iy1, ix0:ix1]
    if inner.size < 9:
        return (cx_def, cy_def)
    p85 = float(np.percentile(inner, 85))
    bright_thr = max(160.0, min(188.0, p85 - 24.0))
    dark_thr = min(162.0, p85 - 38.0)
    if dark_thr < 45.0 or (bright_thr - dark_thr) < 16.0:
        return (cx_def, cy_def)

    bright_core = (gray > bright_thr).astype(np.uint8)
    dark_pair = (gray < dark_thr) & (cv2.dilate(bright_core, np.ones((3, 3), dtype=np.uint8)) > 0)
    # 先在原框横向范围内锁定精确纵行带 [r_top..r_bot]，再沿该 16px 字带向左右扩找连续字符
    seed_x0 = max(0, ix0 - 2)
    seed_x1 = min(gray.shape[1], ix1 + 2)
    row_cnt = dark_pair[:, seed_x0:seed_x1].sum(axis=1)
    mid_r = max(0, min(len(row_cnt) - 1, int(round(cy_def)) - y0))
    if int(row_cnt[max(0, mid_r - 2) : min(len(row_cnt), mid_r + 3)].max(initial=0)) < 2:
        return (cx_def, cy_def)

    max_band_h = max(12, int(round(22.0 * scale720)))
    r_top, r_bot = mid_r, mid_r
    while r_top > 0 and row_cnt[r_top - 1] >= 2 and (r_bot - (r_top - 1) + 1) <= max_band_h:
        r_top -= 1
    while r_bot + 1 < len(row_cnt) and row_cnt[r_bot + 1] >= 2 and ((r_bot + 1) - r_top + 1) <= max_band_h:
        r_bot += 1

    col_cnt = dark_pair[r_top : r_bot + 1, :].sum(axis=0)
    max_gap = max(5, int(round(7.0 * scale720)))
    c_l = max(0, min(len(col_cnt) - 1, ix0))
    c_r = max(c_l, min(len(col_cnt) - 1, ix1 - 1))
    # 向左扩找同基线连续字符（允许 <= max_gap 的字间距）
    gap = 0
    k = c_l - 1
    while k >= 0:
        if col_cnt[k] >= 2:
            c_l = k
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
        k -= 1
    # 向右扩找同基线连续字符
    gap = 0
    k = c_r + 1
    while k < len(col_cnt):
        if col_cnt[k] >= 2:
            c_r = k
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
        k += 1
    # 收紧两端空白像素，并用全字符宽重新精修精确顶/底行边界
    while c_l < c_r and col_cnt[c_l] < 2:
        c_l += 1
    while c_r > c_l and col_cnt[c_r] < 2:
        c_r -= 1
    full_w = c_r - c_l + 1
    if full_w < 6 or full_w > int(round(160.0 * scale720)):
        return (cx_def, cy_def)
    row_cnt_full = dark_pair[:, c_l : c_r + 1].sum(axis=1)
    r_top2, r_bot2 = mid_r, mid_r
    while r_top2 > 0 and row_cnt_full[r_top2 - 1] >= 3 and (r_bot2 - (r_top2 - 1) + 1) <= max_band_h:
        r_top2 -= 1
    while r_bot2 + 1 < len(row_cnt_full) and row_cnt_full[r_bot2 + 1] >= 3 and ((r_bot2 + 1) - r_top2 + 1) <= max_band_h:
        r_bot2 += 1
    cx = float(x0) + 0.5 * float(c_l + c_r)
    cy = float(y0) + 0.5 * float(r_top2 + r_bot2)
    max_cx_shift = max(10.0, float(full_w) * 0.55) if pw < int(round(48.0 * scale720)) else (10.0 * scale720)
    if abs(cx - cx_def) > max_cx_shift or abs(cy - cy_def) > 8.0 * scale720:
        return (cx_def, cy_def)
    return (cx, cy)


def _build_cache_geometry_maps(
    world_grid: Any,
    elevation_provider: Any,
    *,
    cell_scale: int = 2,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]] | None:
    """直接从本地只读缓存（NVDB 高程场 + BTID 多层地形码）构建多层零全景几何参考图。

    同时利用缓存地图全部信息：
    - `true_land`：保留真实外海与内陆河塘（`TERRAIN_WATER_DEEP | TERRAIN_RIVER_NARROW` 为 0），
      内陆建筑/不可走陆地（`TERRAIN_BUILDING`）填为陆地 1，与俯视地图视觉水陆完全一致；
    - `feat`：融合海岸线 + 河岸线 + 0.6 m 高度阶跃（`|∇h| + TERRAIN_CLIFF_1`）+ 内陆建筑轮廓，
      为纯内陆无海岸区域提供强结构消歧特征。
    """
    gw, gh = int(world_grid.width), int(world_grid.height)
    if gw <= 0 or gh <= 0 or elevation_provider is None:
        return None
    th_arr = getattr(elevation_provider, "terrain_height", None)
    tc_arr = getattr(elevation_provider, "terrain_code", None)
    if th_arr is None and tc_arr is None:
        return None

    def _resize_grid(arr: NDArray[Any], is_mask: bool) -> NDArray[np.float32]:
        f = arr.astype(np.float32)
        if f.shape == (gh, gw):
            return f
        interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
        return cv2.resize(f, (gw, gh), interpolation=interp).astype(np.float32)

    land = np.zeros((gh, gw), dtype=np.float32)
    if th_arr is not None:
        h_grid = _resize_grid(np.isfinite(th_arr).astype(np.float32), True)
        land = np.maximum(land, (h_grid > 0.5).astype(np.float32))
    tc_resized: NDArray[np.uint8] | None = None
    if tc_arr is not None:
        tc_resized = (
            tc_arr.astype(np.uint8)
            if tc_arr.shape == (gh, gw)
            else cv2.resize(tc_arr.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST)
        )
        tc_walk = (tc_resized != TERRAIN_WATER_DEEP) & (tc_resized != TERRAIN_RIVER_NARROW) & (tc_resized != TERRAIN_BUILDING)
        land = np.maximum(land, tc_walk.astype(np.float32))
    if float(land.mean()) < 0.01 or float(land.mean()) > 0.995:
        return None

    walkable_cells = land > 0.5
    # 用外海 4-邻域泛洪区分外海与内陆空洞，同时保留显式标注的河塘水体 (`TERRAIN_RIVER_NARROW`) 与建筑 (`TERRAIN_BUILDING`)
    pad_s = np.ones((gh + 2, gw + 2), dtype=np.uint8)
    pad_s[1:-1, 1:-1] = (~walkable_cells).astype(np.uint8)
    cv2.floodFill(pad_s, np.zeros((gh + 4, gw + 4), dtype=np.uint8), (0, 0), (2,))
    outer_sea = pad_s[1:-1, 1:-1] == 2
    inland_water = (tc_resized == TERRAIN_RIVER_NARROW) if tc_resized is not None else np.zeros((gh, gw), dtype=bool)
    inland_building = (
        ((tc_resized == TERRAIN_BUILDING) | ((~walkable_cells) & (~outer_sea) & (~inland_water)))
        if tc_resized is not None
        else ((~walkable_cells) & (~outer_sea))
    )
    true_land = (~(outer_sea | inland_water)).astype(np.float32)

    # 海岸线 + 内陆河塘岸线梯度
    gx_l = cv2.Sobel(true_land, cv2.CV_32F, 1, 0, ksize=3)
    gy_l = cv2.Sobel(true_land, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(gx_l, gy_l)
    # 叠加内陆建筑/不可走障碍轮廓（俯视地图中建筑与平地雪面具有显著边缘对比）
    if np.any(inland_building):
        edge = edge + 0.65 * cv2.GaussianBlur(inland_building.astype(np.float32), (3, 3), 0.8)
    if tc_resized is not None and np.any(tc_resized == TERRAIN_CLIFF_1):
        edge = edge + 0.70 * (tc_resized == TERRAIN_CLIFF_1).astype(np.float32)
    # 叠加 NVDB 0.6 m 悬崖/台地阶梯边缘以支持纯内陆消歧
    if th_arr is not None:
        h_raw = np.asarray(th_arr, dtype=np.float32)
        h_fin = np.isfinite(h_raw)
        if np.any(h_fin):
            h_fill = np.where(h_fin, h_raw, float(np.median(h_raw[h_fin]))).astype(np.float32)
            if h_fill.shape != (gh, gw):
                h_fill = cv2.resize(h_fill, (gw, gh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            gx_h = cv2.Sobel(h_fill, cv2.CV_32F, 1, 0, ksize=3)
            gy_h = cv2.Sobel(h_fill, cv2.CV_32F, 0, 1, ksize=3)
            edge = edge + 0.85 * np.clip(np.hypot(gx_h, gy_h), 0.0, 3.0)
    emax = float(edge.max())
    if emax > 1e-6:
        edge = edge / emax

    sc = max(1, int(cell_scale))
    if sc > 1:
        land_hi = cv2.resize(true_land, (gw * sc, gh * sc), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        edge_hi = cv2.resize(edge, (gw * sc, gh * sc), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    else:
        land_hi, edge_hi = true_land, edge
    return land_hi, edge_hi, walkable_cells


def _estimate_coarse_prior_from_min_zoom(
    min_zoom_bgr: Frame,
    min_zoom_player_uv: Uv,
    gt_land_1x: NDArray[np.float32],
    *,
    horizontal_scale: float = 1.0,
    vertical_scale: float = 1.0,
) -> tuple[GridPoint, float] | None:
    """用广角 `zoom=0.0` 中央去球缘视口与缓存 `gt_land` 做双指标（相关+一致率）及次峰门控粗配准。"""
    if min_zoom_bgr.size == 0 or gt_land_1x.size == 0:
        return None
    fh, fw = int(min_zoom_bgr.shape[0]), int(min_zoom_bgr.shape[1])
    gh, gw = int(gt_land_1x.shape[0]), int(gt_land_1x.shape[1])
    hs = max(0.35, min(1.5, float(horizontal_scale)))
    vs = max(0.5, min(1.0, float(vertical_scale))) if math.isfinite(float(vertical_scale)) else 1.0
    # 避开顶部 3D 球面弯曲天海弧线（y < 0.16）与底部友邻栏（y > 0.68）
    x0, x1 = int(round(fw * 0.12)), int(round(fw * 0.90))
    y0, y1 = int(round(fh * 0.16)), int(round(fh * 0.68))
    if x1 <= x0 + 64 or y1 <= y0 + 64:
        return None
    crop = min_zoom_bgr[y0:y1, x0:x1]
    f_land = _segment_map_land_mask(crop)
    frac_land = float(f_land.mean())
    # 只要视口内包含至少 3% 真实高饱和海面（排除纯内陆 <3% 或纯海面 >90%），即可高置信锁定全岛粗区块
    if frac_land < 0.10 or frac_land > 0.97:
        return None

    scale_y_base = float(fh) / 720.0
    best_score = -1.0
    best_margin = 0.0
    best_pt: GridPoint | None = None
    px_crop = float(min_zoom_player_uv[0]) * fw - float(x0)
    py_crop = float(min_zoom_player_uv[1]) * fh - float(y0)

    pad = 64
    ref = cv2.copyMakeBorder(gt_land_1x, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0.0,))
    # 覆盖国服 zoom=min 实测水平尺度（~10.56 px/cell，16.2 / 0.895 / 1.714）及宽屏/不同缩放档浮动范围。
    for px_per_cell_x720 in (8.4, 9.2, 10.0, 10.8, 11.6):
        ppc_x = px_per_cell_x720 * scale_y_base * hs / vs
        ppc_y = px_per_cell_x720 * scale_y_base * 0.895
        tw = max(16, int(round(crop.shape[1] / ppc_x)))
        th = max(16, int(round(crop.shape[0] / ppc_y)))
        if tw >= ref.shape[1] or th >= ref.shape[0]:
            continue
        tmpl = cv2.resize(f_land, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
        if float(np.std(tmpl)) < 0.09:
            continue
        cc = cv2.matchTemplate(ref, tmpl, cv2.TM_CCOEFF_NORMED)
        sq = cv2.matchTemplate(ref, tmpl, cv2.TM_SQDIFF) / float(max(1, tw * th))
        agree = np.clip(1.0 - np.sqrt(np.maximum(0.0, sq)), 0.0, 1.0)
        comb = (0.62 * np.maximum(0.0, cc) + 0.38 * agree).astype(np.float32)
        _, peak, _, loc = cv2.minMaxLoc(comb)
        if not math.isfinite(peak):
            continue
        # 100×40 格广角模板的自相关主峰宽约 ±20 格：抑制主峰肩部后读取真实次峰，防止中心岛屿被主峰肩部误杀。
        supp = comb.copy()
        lx, ly = int(loc[0]), int(loc[1])
        supp[max(0, ly - 20) : min(supp.shape[0], ly + 21), max(0, lx - 20) : min(supp.shape[1], lx + 21)] = -1.0
        _, sec, _, _ = cv2.minMaxLoc(supp)
        margin = float(peak) - (float(sec) if math.isfinite(sec) else 0.0)
        if float(peak) >= 0.56 and margin >= 0.040 and float(peak) > best_score:
            best_score = float(peak)
            best_margin = margin
            u_est = float(lx - pad) + px_crop / ppc_x
            v_est = float(ly - pad) + py_crop / ppc_y
            best_pt = GridPoint(col=u_est, row=v_est)
    if best_pt is None or best_score < 0.56 or best_margin < 0.040:
        return None
    if not (-6.0 <= best_pt.col <= gw + 6.0 and -6.0 <= best_pt.row <= gh + 6.0):
        return None
    return (
        GridPoint(
            col=max(0.0, min(float(gw - 1), best_pt.col)),
            row=max(0.0, min(float(gh - 1), best_pt.row)),
        ),
        float(best_score),
    )


def resolve_cold_start_phase_lock_without_atlas(
    plain_bgr: Frame,
    grid_bgr: Frame,
    anchor_uv: Uv,
    *,
    world_grid: Any,
    elevation_provider: Any,
    parallax_cells_per_layer: float = PHASE_LOCK_PARALLAX_CELLS_PER_LAYER,
    row_offset_cells: float = 1.0,
    horizontal_scale: float = 1.0,
    vertical_scale: float = 1.0,
    search_bounds: MapSearchBounds | None = None,
    min_zoom_frame: Frame | None = None,
    min_zoom_player_uv: Uv | None = None,
    extra_views: Sequence[tuple[Frame, float, float]] = (),
    chunk_cells: int = 16,
) -> RegistrationResult | None:
    """真正零全景冷启动定位：无需 60 步拼接底图，仅凭本地 `NVDB/BTID` 几何真值 + 16×16 绿线相位锁完成全局定位。

    工作流：
    1. 用同视点 `(plain, grid)` 帧差提取 `PerspectiveGridFit` 锁死亚块相位 `(pu, pv)` 与局部透视单应矩阵；
    2. 若提供广角 `min_zoom_frame`，先与缓存全岛轮廓做 2 ms 粗配准获得冷启动先验（专治纯内陆无海岸无悬崖雪地）；
    3. 将 `plain_bgr` 透视拉正到 `2 px/格` 正交世界尺度，枚举全岛陆地稀疏 `16×16` chunk `(kx, ky)`，
       结合水陆一致率、海岸/悬崖边缘梯度互相关与高程可站立约束锁定唯一块号并反演精确连续坐标。
    """
    fit = extract_green_grid_perspective_fit(
        plain_bgr,
        grid_bgr,
        chunk_cells=chunk_cells,
        horizontal_scale=horizontal_scale,
        vertical_scale=vertical_scale,
        anchor_uv=anchor_uv,
    )
    if fit is None:
        return None
    try:
        rel = fit.project(anchor_uv)
    except LocalizationError:
        return None
    if not (math.isfinite(rel.col) and math.isfinite(rel.row)):
        return None

    sc = 2
    geom = _build_cache_geometry_maps(world_grid, elevation_provider, cell_scale=sc)
    if geom is None:
        return None
    gt_land_hi, gt_edge_hi, walkable_cells = geom
    gh, gw = int(world_grid.height), int(world_grid.width)

    coarse_prior: GridPoint | None = None
    coarse_score: float = 0.0
    if min_zoom_frame is not None and min_zoom_player_uv is not None:
        gt_solid_1x = cv2.resize(gt_land_hi, (gw, gh), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        coarse_hit = _estimate_coarse_prior_from_min_zoom(
            min_zoom_frame,
            min_zoom_player_uv,
            gt_solid_1x,
            horizontal_scale=horizontal_scale,
            vertical_scale=vertical_scale,
        )
        if coarse_hit is not None:
            coarse_prior, coarse_score = coarse_hit

    # 用 PerspectiveGridFit 的 4 个 16×16 区块角点建立「屏幕像素 -> 相对格坐标(2px/格)」精确单应矩阵。
    fh, fw = int(plain_bgr.shape[0]), int(plain_bgr.shape[1])
    y0_px = fit.y0_norm * fh
    y1_px = fit.y1_norm * fh
    x00_px = (fit.x0_intercept_norm + fit.x0_slope_per_y_norm * fit.y0_norm) * fw
    x10_px = (fit.x1_intercept_norm + fit.x1_slope_per_y_norm * fit.y0_norm) * fw
    x01_px = (fit.x0_intercept_norm + fit.x0_slope_per_y_norm * fit.y1_norm) * fw
    x11_px = (fit.x1_intercept_norm + fit.x1_slope_per_y_norm * fit.y1_norm) * fw
    src_quad = np.array(
        [[x00_px, y0_px], [x10_px, y0_px], [x11_px, y1_px], [x01_px, y1_px]],
        dtype=np.float32,
    )
    # 以 anchor 所在格的相对原点为中心，构建 [-28..+28] × [-18..+18] 格的局部正交窗口（约 112×72 px）。
    half_w_c, half_h_c = 26, 16
    win_w, win_h = (2 * half_w_c) * sc, (2 * half_h_c) * sc
    cs = float(chunk_cells)
    pu_base = float(rel.col) % cs
    # 用 0 高程时的参考相位定义窗口原点，后续按候选 chunk 高程精确微调偏移
    pv_base = (float(rel.row) + float(row_offset_cells)) % cs

    def _rel_to_win(rc: float, rr: float) -> tuple[float, float]:
        return ((rc - float(rel.col) + half_w_c) * sc, (rr - float(rel.row) + half_h_c) * sc)

    dst_quad = np.array(
        [
            _rel_to_win(fit.col0, fit.row0),
            _rel_to_win(fit.col0 + fit.col_span, fit.row0),
            _rel_to_win(fit.col0 + fit.col_span, fit.row1),
            _rel_to_win(fit.col0, fit.row1),
        ],
        dtype=np.float32,
    )
    h_mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
    def _prepare_warped_view(view_bgr: Frame, mask_player: bool) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_], float] | None:
        vsrc = np.zeros((fh, fw), dtype=np.uint8)
        vsrc[int(round(fh * 0.085)) : int(round(fh * 0.71)), int(round(fw * 0.095)) : int(round(fw * 0.96))] = 255
        vsrc[0 : int(round(fh * 0.14)), int(round(fw * 0.74)) : fw] = 0
        if mask_player:
            ax_p, ay_p = int(round(anchor_uv[0] * fw)), int(round(anchor_uv[1] * fh))
            vsrc[max(0, ay_p - 28) : min(fh, ay_p + 44), max(0, ax_p - 55) : min(fw, ax_p + 55)] = 0
        wb = cv2.warpPerspective(view_bgr, h_mat, (win_w, win_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        wv = cv2.warpPerspective(vsrc, h_mat, (win_w, win_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 128
        if int(wv.sum()) < int(win_w * win_h * 0.25):
            return None
        fl = _segment_map_land_mask(wb)
        gw_gray = cv2.cvtColor(wb, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx_w = cv2.Sobel(gw_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_w = cv2.Sobel(gw_gray, cv2.CV_32F, 0, 1, ksize=3)
        fe = np.hypot(gx_w, gy_w)
        iv = cv2.erode(wv.astype(np.uint8) * 255, np.ones((5, 5), dtype=np.uint8)) > 0
        if int(iv.sum()) < 100:
            iv = wv
        fe_max = float(fe[iv].max()) if np.any(iv) else 0.0
        if fe_max > 1e-6:
            fe = np.clip(fe / fe_max, 0.0, 1.0)
        wf = 1.0 - float(fl[wv].mean())
        return (fl, fe, wv, iv, wf)

    base_view = _prepare_warped_view(plain_bgr, mask_player=True)
    if base_view is None:
        return None
    views_ready: list[tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_], float, float, float]] = [
        (*base_view, 0.0, 0.0)
    ]
    for ex_bgr, du_sh, dv_sh in extra_views:
        if ex_bgr is not None and ex_bgr.shape[:2] == (fh, fw):
            ev = _prepare_warped_view(ex_bgr, mask_player=False)
            if ev is not None:
                views_ready.append((*ev, float(du_sh), float(dv_sh)))
    water_frac = base_view[4]

    max_kx = max(1, int(math.ceil(gw / cs)))
    max_ky = max(1, int(math.ceil(gh / cs)))
    gt_h_hi, gt_w_hi = gt_land_hi.shape[:2]

    def _masked_ncc(a: NDArray[np.float32], b: NDArray[np.float32], m: NDArray[np.bool_]) -> float:
        av = a[m]
        bv = b[m]
        if av.size < 20:
            return 0.0
        am = av - float(av.mean())
        bm = bv - float(bv.mean())
        denom = math.sqrt(float(np.dot(am, am)) * float(np.dot(bm, bm)))
        if denom < 1e-6:
            return 0.0
        return float(np.dot(am, bm)) / denom

    scored: list[tuple[float, float, float]] = []
    for kx in range(max_kx):
        u0 = kx * cs + pu_base
        if not (0.0 <= u0 < float(gw)):
            continue
        if search_bounds is not None and not (search_bounds.min_col - 2.0 <= u0 <= search_bounds.max_col + 2.0):
            continue
        for ky in range(max_ky):
            v0 = ky * cs + pv_base
            if not (0.0 <= v0 < float(gh)):
                continue
            if search_bounds is not None and not (search_bounds.min_row - 2.0 <= v0 <= search_bounds.max_row + 2.0):
                continue

            # 1 步高程视差自洽精修
            ez, _, _ = elevation_provider.sample_elevation(u0, v0)
            elev_m = max(-1.5, min(8.0, float(ez))) if (ez is not None and math.isfinite(float(ez))) else 0.0
            u_c, v_c = world_grid.green_grid_phase_to_continuous(
                rel.col,
                rel.row,
                prior_u=u0,
                prior_v=v0,
                elevation_m=elev_m,
                parallax_cells_per_layer=parallax_cells_per_layer,
                row_offset_cells=row_offset_cells,
                chunk_size=chunk_cells,
            )
            if not (0.0 <= u_c < float(gw) and 0.0 <= v_c < float(gh)):
                continue
            # 角色站立点必须落在陆地或其 ±1 格沿岸邻域内，直接排除纯深海 chunk
            ci, ri = int(math.floor(u_c)), int(math.floor(v_c))
            y_lo, y_hi = max(0, ri - 1), min(gh, ri + 2)
            x_lo, x_hi = max(0, ci - 1), min(gw, ci + 2)
            if not bool(np.any(walkable_cells[y_lo:y_hi, x_lo:x_hi])):
                continue

            # 联合主视口与可选平移视口在缓存几何图上联合打分（无曲变多视口消歧）
            v_scores: list[float] = []
            for v_land, v_edge, v_mask, v_inner, v_wf, du_sh, dv_sh in views_ready:
                cx_hi = int(round((u_c + du_sh - half_w_c) * sc))
                cy_hi = int(round((v_c + dv_sh - half_h_c) * sc))
                ref_land = np.zeros((win_h, win_w), dtype=np.float32)
                ref_edge = np.zeros((win_h, win_w), dtype=np.float32)
                sx0, sy0 = max(0, cx_hi), max(0, cy_hi)
                sx1, sy1 = min(gt_w_hi, cx_hi + win_w), min(gt_h_hi, cy_hi + win_h)
                if sx1 <= sx0 or sy1 <= sy0:
                    continue
                dx0, dy0 = sx0 - cx_hi, sy0 - cy_hi
                ref_land[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = gt_land_hi[sy0:sy1, sx0:sx1]
                ref_edge[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = gt_edge_hi[sy0:sy1, sx0:sx1]

                land_agree = 1.0 - float(np.mean(np.abs(v_land[v_mask] - ref_land[v_mask])))
                edge_corr = max(0.0, _masked_ncc(v_edge, ref_edge, v_inner))
                if 0.05 <= v_wf <= 0.95:
                    land_corr = max(0.0, _masked_ncc(v_land, ref_land, v_mask))
                    v_scores.append(0.42 * land_corr + 0.33 * land_agree + 0.25 * edge_corr)
                else:
                    v_scores.append(0.30 * land_agree + 0.70 * edge_corr)
            if not v_scores:
                continue
            sc_val = float(sum(v_scores) / len(v_scores))

            if coarse_prior is not None:
                d_prior = math.hypot(u_c - coarse_prior.col, v_c - coarse_prior.row)
                prior_w = 0.28 if coarse_score >= 0.65 else 0.18
                sc_val += prior_w * math.exp(-0.5 * (d_prior / 8.0) ** 2)
            scored.append((sc_val, u_c, v_c))

    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    best_sc, best_u, best_v = scored[0]
    second_sc = scored[1][0] if len(scored) >= 2 else 0.0
    margin = best_sc - second_sc
    min_req = 0.44
    min_margin = 0.060 if len(scored) >= 2 else 0.0
    # 严禁在次峰间隔不足时瞎猜位置下地乱走：直接返回 None 触发上层大地图平移多视口消歧或显式报错！
    if best_sc < min_req or (len(scored) >= 2 and margin < min_margin):
        return None

    return RegistrationResult(
        point=GridPoint(col=best_u, row=best_v),
        score=min(0.96, float(best_sc)),
        second_peak_margin=max(0.0, float(margin)),
        error_cells=0.10,
        used_perspective_grid=True,
        stage="cold_phase_lock",
    )


class AtlasRegistration:
    """单尺度底图配准引擎：RGB -> RGB+Sobel 梯度融合 -> 16×16 加载网格开关差分。"""

    REGISTRATION_VIEW_ROI: UvRect = (0.200, 0.120, 0.800, 0.675)
    DEFAULT_MIN_SCORE: float = 0.65
    DEFAULT_MIN_PEAK_MARGIN: float = 0.04
    DEFAULT_MIN_TEXTURE_STDDEV: float = 8.0
    DEFAULT_MIN_GRADIENT_MEAN: float = 3.0
    CHUNK_CELLS: int = 16
    CN_CELL_HEIGHT_FRACTION_AT_MAX_ZOOM: float = 0.0225
    CN_PERSPECTIVE_ASPECT_Y_OVER_X: float = 0.895
    ATLAS_DOWNSAMPLE: float = 0.25
    OCEAN_IMPLAUSIBLE_PENALTY: float = 0.18
    PRIOR_DISTANCE_PENALTY_WEIGHT: float = 0.08

    def __init__(self, *, atlas_downsample: float = ATLAS_DOWNSAMPLE) -> None:
        if not math.isfinite(atlas_downsample) or not (0.05 <= atlas_downsample <= 1.0):
            raise ValueError("atlas_downsample 必须在 [0.05, 1.0] 范围内。")
        self.atlas_downsample = float(atlas_downsample)

    @classmethod
    def build_aspect_normalized_default_projection(
        cls,
        viewport_width: int,
        viewport_height: int,
        atlas_meta: AtlasMeta,
        *,
        horizontal_scale: float = 1.0,
        vertical_scale: float = 1.0,
    ) -> MaxZoomProjection:
        """按视口真实宽高比（含 21:9 横向与 16:10 纵向压缩还原）与底图 `pixels_per_cell` 构建单尺度最大缩放投影。"""
        if (
            viewport_width <= 0
            or viewport_height <= 0
            or not math.isfinite(atlas_meta.pixels_per_cell)
            or atlas_meta.pixels_per_cell <= 0.0
        ):
            raise LocalizationError("projection_missing", "Invalid viewport or atlas scale.")
        eff_hs = (
            min(1.0, max(0.4, float(horizontal_scale)))
            if math.isfinite(float(horizontal_scale))
            else 1.0
        )
        eff_vs = (
            min(1.0, max(0.5, float(vertical_scale)))
            if math.isfinite(float(vertical_scale))
            else 1.0
        )
        aspect = (float(viewport_width) / eff_hs) / (float(viewport_height) / eff_vs)
        atlas_px_per_w = (aspect / cls.CN_CELL_HEIGHT_FRACTION_AT_MAX_ZOOM) * atlas_meta.pixels_per_cell
        atlas_px_per_h = (
            1.0 / (cls.CN_CELL_HEIGHT_FRACTION_AT_MAX_ZOOM * cls.CN_PERSPECTIVE_ASPECT_Y_OVER_X)
        ) * atlas_meta.pixels_per_cell
        return MaxZoomProjection(
            viewport_width=int(viewport_width),
            viewport_height=int(viewport_height),
            projection_id="cn-aspect-default",
            atlas_pixels_per_screen_width=atlas_px_per_w,
            atlas_pixels_per_screen_height=atlas_px_per_h,
            scale_y_ratio=1.01,
        )

    @classmethod
    def try_extract_grid_diff_lines(
        cls,
        no_grid_bgr: Frame | None,
        grid_bgr: Frame | None,
        *,
        expected_delta_x_norm: float | None = None,
        expected_delta_y_norm: float | None = None,
    ) -> GridDiffLines | None:
        """从同视点 `(plain, grid)` 开关帧差中提取相邻 16 格绿色区块网格线。"""
        if (
            no_grid_bgr is None
            or grid_bgr is None
            or no_grid_bgr.size == 0
            or grid_bgr.size == 0
            or no_grid_bgr.shape != grid_bgr.shape
            or no_grid_bgr.ndim != 3
        ):
            return None
        h, w = int(no_grid_bgr.shape[0]), int(no_grid_bgr.shape[1])
        abs_diff = cv2.absdiff(grid_bgr, no_grid_bgr).astype(np.float32)
        mean_diff = np.clip(abs_diff.mean(axis=2) - 7.0, 0.0, 50.0)

        y_rect = _try_pixel_rect(w, h, (0.165, 0.119, 0.849, 0.731))
        if y_rect is None:
            return None
        yx, yy, yw, yh = y_rect
        y_profile = mean_diff[yy : yy + yh, yx : yx + yw].mean(axis=1).astype(np.float64)
        y_peaks = [
            p
            for p in cls._find_peaks(y_profile, 5, max(4, int(round(h * 0.10))))
            if p[1] > 2.5
        ]
        y_peaks.sort(key=lambda p: p[0])
        if len(y_peaks) < 2:
            return None

        y_rad = max(2, int(round(h * 0.009)))
        row_lines = [cls._refine_centroid(y_profile, idx, y_rad) + yy for idx, _ in y_peaks]
        row0_px, row1_px = cls._select_best_adjacent_pair(
            row_lines,
            expected_delta_y_norm * h if expected_delta_y_norm is not None else None,
        )

        x_rect = _try_pixel_rect(w, h, (0.285, 0.125, 0.730, 0.674))
        if x_rect is None:
            return None
        xx, xy, xw, xh = x_rect
        x_field = mean_diff[xy : xy + xh, xx : xx + xw].copy()
        band = max(2, int(round(h * 0.011)))
        for ry in row_lines:
            r0 = max(0, min(xh, int(round(ry - xy - band))))
            r1 = max(0, min(xh, int(round(ry - xy + band))))
            if r1 > r0:
                x_field[r0:r1, :] = 0.0

        x_profile = x_field.mean(axis=0).astype(np.float64)
        all_x_peaks = [
            p
            for p in cls._find_peaks(x_profile, 5, max(4, int(round(w * 0.088))))
            if p[1] > 1.0
        ]
        all_x_peaks.sort(key=lambda p: p[0])
        if len(all_x_peaks) < 2:
            return None

        x_peaks = cls._select_best_peak_pair(
            all_x_peaks,
            expected_delta_x_norm * w if expected_delta_x_norm is not None else None,
        )
        seg_h = max(4, int(round(h * 0.052)))
        step_h = max(4, int(round(h * 0.046)))
        rad = max(3, int(round(w * 0.014)))

        fitted_cols: list[tuple[float, float]] = []
        for xp_idx, _ in x_peaks:
            pts: list[tuple[float, float]] = []
            for k in range(0, xh - seg_h + 1, step_h):
                seg_prof = x_field[k : k + seg_h, :].mean(axis=0).astype(np.float64)
                lo = max(0, xp_idx - rad)
                hi = min(len(seg_prof) - 1, xp_idx + rad)
                local_max = float(np.max(seg_prof[lo : hi + 1])) if hi >= lo else 0.0
                if local_max > 2.0:
                    x_pos = cls._refine_centroid(seg_prof, xp_idx, rad) + xx
                    y_pos = xy + k + seg_h * 0.5
                    pts.append((y_pos / float(h), x_pos / float(w)))
            if len(pts) < 2:
                return None
            fitted_cols.append(cls._fit_line(pts))

        return GridDiffLines(
            x0_intercept_norm=fitted_cols[0][0],
            x0_slope_per_y_norm=fitted_cols[0][1],
            x1_intercept_norm=fitted_cols[1][0],
            x1_slope_per_y_norm=fitted_cols[1][1],
            y0_norm=row0_px / float(h),
            y1_norm=row1_px / float(h),
        )

    @classmethod
    def try_calibrate_projection_from_grid_diff(
        cls,
        no_grid_bgr: Frame,
        grid_bgr: Frame,
        atlas_meta: AtlasMeta,
        *,
        reference_projection: MaxZoomProjection | None = None,
    ) -> MaxZoomProjection | None:
        """从 `(plain, grid)` 帧差直接标定当前视口的单尺度 `MaxZoomProjection`。"""
        if not math.isfinite(atlas_meta.pixels_per_cell) or atlas_meta.pixels_per_cell <= 0.0:
            return None
        fh, fw = int(no_grid_bgr.shape[0]), int(no_grid_bgr.shape[1])
        exp_dx: float | None = None
        exp_dy: float | None = None
        if reference_projection is not None and reference_projection.matches_viewport(fw, fh):
            exp_dx = (cls.CHUNK_CELLS * atlas_meta.pixels_per_cell) / reference_projection.atlas_pixels_per_screen_width
            exp_dy = (cls.CHUNK_CELLS * atlas_meta.pixels_per_cell) / (
                reference_projection.atlas_pixels_per_screen_height * reference_projection.scale_y_ratio
            )

        lines = cls.try_extract_grid_diff_lines(
            no_grid_bgr, grid_bgr, expected_delta_x_norm=exp_dx, expected_delta_y_norm=exp_dy
        )
        if lines is None:
            return None
        mid_y = (lines.y0_norm + lines.y1_norm) * 0.5
        dx = (lines.x1_intercept_norm + lines.x1_slope_per_y_norm * mid_y) - (
            lines.x0_intercept_norm + lines.x0_slope_per_y_norm * mid_y
        )
        dy = lines.y1_norm - lines.y0_norm
        if not (math.isfinite(dx) and math.isfinite(dy) and dx > 0.04 and dy > 0.04):
            return None
        if exp_dx is not None and exp_dy is not None:
            rx = dx / exp_dx
            ry = dy / exp_dy
            if not (0.72 <= rx <= 1.28 and 0.72 <= ry <= 1.28):
                return None
        return MaxZoomProjection(
            viewport_width=fw,
            viewport_height=fh,
            projection_id="grid-diff-calibrated",
            atlas_pixels_per_screen_width=(cls.CHUNK_CELLS / dx) * atlas_meta.pixels_per_cell,
            atlas_pixels_per_screen_height=(cls.CHUNK_CELLS / dy) * atlas_meta.pixels_per_cell,
            scale_y_ratio=1.0,
        )

    @classmethod
    def try_fit_grid_diff(
        cls,
        no_grid_bgr: Frame,
        grid_bgr: Frame,
        coarse_projector: Callable[[Uv], GridPoint],
        *,
        expected_delta_x_norm: float | None = None,
        expected_delta_y_norm: float | None = None,
    ) -> PerspectiveGridFit | None:
        """结合粗配准映射把帧差绿线对齐到整 16 格区块编号，产出局部透视模型。"""
        lines = cls.try_extract_grid_diff_lines(
            no_grid_bgr,
            grid_bgr,
            expected_delta_x_norm=expected_delta_x_norm,
            expected_delta_y_norm=expected_delta_y_norm,
        )
        if lines is None:
            return None
        mid_y = (lines.y0_norm + lines.y1_norm) * 0.5
        x0_mid = lines.x0_intercept_norm + lines.x0_slope_per_y_norm * mid_y
        col0 = round(coarse_projector((x0_mid, mid_y)).col / cls.CHUNK_CELLS) * cls.CHUNK_CELLS
        row0 = round(coarse_projector((0.5, lines.y0_norm)).row / cls.CHUNK_CELLS) * cls.CHUNK_CELLS
        row1 = round(coarse_projector((0.5, lines.y1_norm)).row / cls.CHUNK_CELLS) * cls.CHUNK_CELLS
        if abs((row1 - row0) - cls.CHUNK_CELLS) > 1e-6:
            return None
        return PerspectiveGridFit(
            col0=float(col0),
            col_span=float(cls.CHUNK_CELLS),
            x0_intercept_norm=lines.x0_intercept_norm,
            x0_slope_per_y_norm=lines.x0_slope_per_y_norm,
            x1_intercept_norm=lines.x1_intercept_norm,
            x1_slope_per_y_norm=lines.x1_slope_per_y_norm,
            row0=float(row0),
            row1=float(row1),
            y0_norm=lines.y0_norm,
            y1_norm=lines.y1_norm,
        )

    @classmethod
    def has_sufficient_texture(cls, bgr: Frame) -> tuple[bool, float, float]:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        stddev = float(np.std(gray.astype(np.float32)))
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        energy = float(np.mean(mag))
        ok = stddev >= cls.DEFAULT_MIN_TEXTURE_STDDEV and math.isfinite(energy) and energy >= cls.DEFAULT_MIN_GRADIENT_MEAN
        return (ok, stddev, energy)

    @staticmethod
    def _prepare_masked_view(
        frame_bgr: Frame,
        view_rect: tuple[int, int, int, int],
        nameplate_box: UvRect | None,
    ) -> tuple[Frame, int]:
        vx, vy, vw, vh = view_rect
        crop = frame_bgr[vy : vy + vh, vx : vx + vw].copy()
        valid_pixels = vw * vh
        if nameplate_box is not None:
            fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
            plate_rect = _try_pixel_rect(fw, fh, nameplate_box)
            if plate_rect is not None:
                px, py, pw, ph = plate_rect
                lx0 = max(0, px - vx)
                ly0 = max(0, py - vy)
                lx1 = min(vw, px + pw - vx)
                ly1 = min(vh, py + ph - vy)
                if lx1 > lx0 and ly1 > ly0:
                    valid_pixels -= (lx1 - lx0) * (ly1 - ly0)
                    mean_bgr = tuple(int(round(v)) for v in cv2.mean(crop)[:3])
                    cv2.rectangle(crop, (lx0, ly0), (lx1 - 1, ly1 - 1), mean_bgr, -1)
        return (crop, valid_pixels)

    def _build_work_mats(
        self,
        atlas_bgr: Frame,
        view_crop: Frame,
        view_rect: tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        projection: MaxZoomProjection,
    ) -> tuple[Frame, Frame] | None:
        ah, aw = int(atlas_bgr.shape[0]), int(atlas_bgr.shape[1])
        work_w = max(8, int(round(aw * self.atlas_downsample)))
        work_h = max(8, int(round(ah * self.atlas_downsample)))
        _, _, vw, vh = view_rect
        view_norm_w = vw / float(frame_w)
        view_norm_h = vh / float(frame_h)
        tpl_w = max(8, int(round(view_norm_w * projection.atlas_pixels_per_screen_width * self.atlas_downsample)))
        tpl_h = max(
            8,
            int(
                round(
                    view_norm_h
                    * projection.atlas_pixels_per_screen_height
                    * projection.scale_y_ratio
                    * self.atlas_downsample
                )
            ),
        )
        if tpl_w >= work_w or tpl_h >= work_h:
            return None
        work_atlas = cv2.resize(atlas_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        template = cv2.resize(view_crop, (tpl_w, tpl_h), interpolation=cv2.INTER_AREA)
        return (work_atlas, template)

    @staticmethod
    def _compute_gradient_feature(bgr: Frame) -> NDArray[np.float32]:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        blurred = cv2.GaussianBlur(gray, (3, 3), 0.0)
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        return cv2.GaussianBlur(mag, (3, 3), 0.0).astype(np.float32)

    @staticmethod
    def _mask_outside_rect(scores: NDArray[np.float32], allowed: tuple[int, int, int, int]) -> None:
        ax, ay, aw, ah = allowed
        sh, sw = scores.shape
        if aw <= 0 or ah <= 0:
            scores.fill(-1.0)
            return
        if ax == 0 and ay == 0 and aw == sw and ah == sh:
            return
        if ay > 0:
            scores[:ay, :] = -1.0
        if ay + ah < sh:
            scores[ay + ah :, :] = -1.0
        if ax > 0:
            scores[ay : ay + ah, :ax] = -1.0
        if ax + aw < sw:
            scores[ay : ay + ah, ax + aw :] = -1.0

    def _compute_masked_scores(
        self,
        work_atlas: Frame,
        template: Frame,
        atlas_meta: AtlasMeta,
        anchor_in_view_x: float,
        anchor_in_view_y: float,
        search_bounds: MapSearchBounds | None,
    ) -> tuple[NDArray[np.float32], tuple[int, int, int, int]]:
        scores = cv2.matchTemplate(work_atlas, template, cv2.TM_CCOEFF_NORMED).astype(np.float32)
        scores = np.where(np.isfinite(scores), scores, -1.0).astype(np.float32)
        sh, sw = scores.shape
        allowed = (0, 0, sw, sh)
        if search_bounds is not None and search_bounds.is_valid:
            cells_to_px = atlas_meta.pixels_per_cell * self.atlas_downsample
            tpl_h, tpl_w = template.shape[:2]
            min_x = int(math.floor((search_bounds.min_col - atlas_meta.grid_at_pixel_zero.col) * cells_to_px - anchor_in_view_x * tpl_w))
            max_x = int(math.ceil((search_bounds.max_col - atlas_meta.grid_at_pixel_zero.col) * cells_to_px - anchor_in_view_x * tpl_w))
            min_y = int(math.floor((search_bounds.min_row - atlas_meta.grid_at_pixel_zero.row) * cells_to_px - anchor_in_view_y * tpl_h))
            max_y = int(math.ceil((search_bounds.max_row - atlas_meta.grid_at_pixel_zero.row) * cells_to_px - anchor_in_view_y * tpl_h))
            cx0 = max(0, min_x)
            cy0 = max(0, min_y)
            cx1 = min(sw, max_x + 1)
            cy1 = min(sh, max_y + 1)
            if cx1 > cx0 and cy1 > cy0:
                allowed = (cx0, cy0, cx1 - cx0, cy1 - cy0)
                self._mask_outside_rect(scores, allowed)
            else:
                scores.fill(-1.0)
                allowed = (0, 0, 0, 0)
        return (scores, allowed)

    @staticmethod
    def _top_two_peaks(scores: NDArray[np.float32], suppress_radius: int) -> tuple[float, float, tuple[int, int]]:
        _, best_val, _, best_loc = cv2.minMaxLoc(scores)
        bx, by = int(best_loc[0]), int(best_loc[1])
        suppressed = scores.copy()
        sh, sw = suppressed.shape
        x0 = max(0, bx - suppress_radius)
        y0 = max(0, by - suppress_radius)
        x1 = min(sw, bx + suppress_radius + 1)
        y1 = min(sh, by + suppress_radius + 1)
        if x1 > x0 and y1 > y0:
            suppressed[y0:y1, x0:x1] = -1.0
        _, second_val, _, _ = cv2.minMaxLoc(suppressed)
        b = float(best_val) if math.isfinite(best_val) else -1.0
        s = float(second_val) if math.isfinite(second_val) else -1.0
        return (b, s, (bx, by))

    def _evaluate_score_map(
        self,
        scores: NDArray[np.float32],
        allowed: tuple[int, int, int, int],
        tpl_w: int,
        tpl_h: int,
        atlas_meta: AtlasMeta,
        prior_cell: GridPoint | None,
        anchor_in_view_x: float,
        anchor_in_view_y: float,
        max_prior_radius_cells: float | None,
        bounded_min_raw: float,
    ) -> tuple[float, float, tuple[int, int]]:
        ax, ay, aw, ah = allowed
        if aw <= 0 or ah <= 0:
            return (-1.0, -1.0, (0, 0))

        if prior_cell is not None:
            cells_to_px = atlas_meta.pixels_per_cell * self.atlas_downsample
            prior_x = (prior_cell.col - atlas_meta.grid_at_pixel_zero.col) * cells_to_px
            prior_y = (prior_cell.row - atlas_meta.grid_at_pixel_zero.row) * cells_to_px
            px = int(round(prior_x - anchor_in_view_x * tpl_w))
            py = int(round(prior_y - anchor_in_view_y * tpl_h))

            if max_prior_radius_cells is not None and math.isfinite(max_prior_radius_cells) and max_prior_radius_cells > 0.0:
                bound_rad = max(8, int(round(max_prior_radius_cells * cells_to_px)))
                bx0 = max(ax, px - bound_rad)
                by0 = max(ay, py - bound_rad)
                bx1 = min(ax + aw, px + bound_rad + 1)
                by1 = min(ay + ah, py + bound_rad + 1)
                if bx1 - bx0 > 4 and by1 - by0 > 4:
                    local = scores[by0:by1, bx0:bx1].astype(np.float64)
                    valid = np.isfinite(local) & (local > -0.99)
                    ys = (np.arange(by0, by1, dtype=np.float64) - py) / max(1e-6, cells_to_px)
                    xs = (np.arange(bx0, bx1, dtype=np.float64) - px) / max(1e-6, cells_to_px)
                    dist_ratio = np.hypot(xs[None, :], ys[:, None]) / float(max_prior_radius_cells)
                    eligible = valid & (dist_ratio <= 1.05)
                    if not np.any(eligible):
                        return (-1.0, -1.0, (0, 0))
                    # 对称先验窗口内施加 -0.08 * distRatio^2 距离偏好，打破对称地标平局而不压制真实强峰。
                    rank_map = np.where(
                        eligible,
                        local - self.PRIOR_DISTANCE_PENALTY_WEIGHT * (dist_ratio ** 2),
                        -np.inf,
                    )
                    flat_idx = int(np.argmax(rank_map))
                    best_r, best_c = divmod(flat_idx, local.shape[1])
                    best_raw = float(local[best_r, best_c])
                    best_pt = (bx0 + best_c, by0 + best_r)
                    bg_mean = float(np.mean(local[valid])) if np.any(valid) else 0.0
                    if math.isfinite(best_raw) and best_raw >= bounded_min_raw and (best_raw - bg_mean) >= 0.10:
                        return (best_raw, min(best_raw - self.DEFAULT_MIN_PEAK_MARGIN, bg_mean), best_pt)
                    return (best_raw, best_raw, best_pt)
                return (-1.0, -1.0, (0, 0))

            near_rad = max(10, int(round(10.0 * cells_to_px)))
            nx0, ny0 = max(ax, px - near_rad), max(ay, py - near_rad)
            nx1, ny1 = min(ax + aw, px + near_rad), min(ay + ah, py + near_rad)
            if nx1 - nx0 > 4 and ny1 - ny0 > 4:
                near_sub = scores[ny0:ny1, nx0:nx1]
                _, nv, _, npt = cv2.minMaxLoc(near_sub)
                _, gbest, _, _ = cv2.minMaxLoc(scores)
                if math.isfinite(nv) and float(nv) >= self.DEFAULT_MIN_SCORE and float(nv) >= float(gbest) - 0.08:
                    return (float(nv), float(nv) - self.DEFAULT_MIN_PEAK_MARGIN, (nx0 + int(npt[0]), ny0 + int(npt[1])))

            rad = max(16, min(tpl_w, tpl_h) // 2)
            lx0, ly0 = max(ax, px - rad), max(ay, py - rad)
            lx1, ly1 = min(ax + aw, px + rad), min(ay + ah, py + rad)
            if lx1 - lx0 > 8 and ly1 - ly0 > 8:
                lv, l2, lpt = self._top_two_peaks(scores[ly0:ly1, lx0:lx1], max(4, min(tpl_w, tpl_h) // 6))
                local_margin = min(self.DEFAULT_MIN_PEAK_MARGIN, 0.025) if lv >= 0.78 else self.DEFAULT_MIN_PEAK_MARGIN
                if lv >= self.DEFAULT_MIN_SCORE and (lv - l2) >= local_margin:
                    return (lv, l2, (lx0 + lpt[0], ly0 + lpt[1]))

        return self._top_two_peaks(scores, max(6, min(tpl_w, tpl_h) // 5))

    def register(
        self,
        max_zoom_frame_bgr: Frame,
        atlas_bgr: Frame,
        atlas_meta: AtlasMeta,
        projection: MaxZoomProjection,
        anchor_uv: Uv,
        *,
        nameplate_box: UvRect | None = None,
        perspective_grid: PerspectiveGridFit | None = None,
        prior_cell: GridPoint | None = None,
        min_score: float = DEFAULT_MIN_SCORE,
        min_peak_margin: float = DEFAULT_MIN_PEAK_MARGIN,
        max_prior_radius_cells: float | None = None,
        search_bounds: MapSearchBounds | None = None,
    ) -> RegistrationResult:
        """执行 Stage 1（纯 RGB）与 Stage 2（`0.55*RGB + 0.45*SobelGradMag`）单尺度底图配准。"""
        if max_zoom_frame_bgr.size == 0 or atlas_bgr.size == 0:
            raise LocalizationError("projection_missing", "Frame or atlas is empty.")
        fh, fw = int(max_zoom_frame_bgr.shape[0]), int(max_zoom_frame_bgr.shape[1])
        if not projection.matches_viewport(fw, fh):
            raise LocalizationError("projection_missing", "Projection does not match current viewport.")
        if not math.isfinite(atlas_meta.pixels_per_cell) or atlas_meta.pixels_per_cell <= 0.0:
            raise LocalizationError("projection_missing", "Invalid atlas pixels_per_cell.")
        view_rect = _try_pixel_rect(fw, fh, self.REGISTRATION_VIEW_ROI)
        if view_rect is None:
            raise LocalizationError("projection_missing", "Invalid registration ROI.")

        view_crop, valid_pixels = self._prepare_masked_view(max_zoom_frame_bgr, view_rect, nameplate_box)
        textured, stddev, energy = self.has_sufficient_texture(view_crop)
        if not textured:
            raise LocalizationError(
                "weak_texture",
                f"Insufficient texture before matching: std={stddev:.2f}, energy={energy:.2f}, valid={valid_pixels}",
            )

        work_pair = self._build_work_mats(atlas_bgr, view_crop, view_rect, fw, fh, projection)
        if work_pair is None:
            raise LocalizationError("projection_missing", "Calibrated template exceeds atlas dimensions.")
        work_atlas, template = work_pair
        tpl_h, tpl_w = template.shape[:2]

        vx, vy, vw, vh = view_rect
        anchor_in_view_x = (anchor_uv[0] * fw - vx) / float(vw)
        anchor_in_view_y = (anchor_uv[1] * fh - vy) / float(vh)
        atlas_w_cells = atlas_meta.width_cells or (atlas_bgr.shape[1] / atlas_meta.pixels_per_cell)
        atlas_h_cells = atlas_meta.height_cells or (atlas_bgr.shape[0] / atlas_meta.pixels_per_cell)
        quadrant_constrained = search_bounds is not None and search_bounds.is_constrained(atlas_w_cells, atlas_h_cells)

        rgb_scores, allowed = self._compute_masked_scores(
            work_atlas, template, atlas_meta, anchor_in_view_x, anchor_in_view_y, search_bounds
        )
        best_val, second_val, best_loc = self._evaluate_score_map(
            rgb_scores,
            allowed,
            tpl_w,
            tpl_h,
            atlas_meta,
            prior_cell,
            anchor_in_view_x,
            anchor_in_view_y,
            max_prior_radius_cells,
            bounded_min_raw=0.58,
        )
        margin = best_val - second_val
        eff_min_score = min(min_score, 0.58) if (max_prior_radius_cells is not None and prior_cell is not None) else min_score
        eff_min_margin = min(min_peak_margin, 0.025) if best_val >= 0.78 else min_peak_margin
        strong_distinct = (best_val >= 0.56 and margin >= 0.18) or (
            quadrant_constrained and best_val >= 0.54 and margin >= 0.10
        )

        accepted = strong_distinct or (best_val >= eff_min_score and margin >= eff_min_margin)
        final_score = best_val
        final_margin = margin
        final_loc = best_loc
        stage: Literal["rgb", "rgb_grad_fused", "grid_diff"] = "rgb"

        if not accepted:
            atlas_grad = self._compute_gradient_feature(work_atlas)
            tpl_grad = self._compute_gradient_feature(template)
            grad_scores = cv2.matchTemplate(atlas_grad, tpl_grad, cv2.TM_CCOEFF_NORMED).astype(np.float32)
            grad_scores = np.where(np.isfinite(grad_scores), grad_scores, -1.0).astype(np.float32)
            fused_scores = (0.55 * rgb_scores + 0.45 * grad_scores).astype(np.float32)
            self._mask_outside_rect(fused_scores, allowed)

            fused_bounded_min = 0.46 if (quadrant_constrained or prior_cell is not None) else 0.55
            f_best, f_second, f_loc = self._evaluate_score_map(
                fused_scores,
                allowed,
                tpl_w,
                tpl_h,
                atlas_meta,
                prior_cell,
                anchor_in_view_x,
                anchor_in_view_y,
                max_prior_radius_cells,
                bounded_min_raw=fused_bounded_min,
            )
            f_margin = f_best - f_second
            rgb_at_fused = (
                float(rgb_scores[f_loc[1], f_loc[0]])
                if (0 <= f_loc[1] < rgb_scores.shape[0] and 0 <= f_loc[0] < rgb_scores.shape[1])
                else -1.0
            )
            if quadrant_constrained or (prior_cell is not None and max_prior_radius_cells is not None):
                fused_ok = (
                    (f_best >= 0.60 and f_margin >= 0.04 and rgb_at_fused >= 0.50)
                    or (f_best >= 0.48 and f_margin >= 0.06 and rgb_at_fused >= 0.30)
                    or (f_best >= 0.44 and f_margin >= 0.14 and rgb_at_fused >= 0.28)
                )
            else:
                fused_ok = (f_best >= 0.66 and f_margin >= 0.05 and rgb_at_fused >= 0.54) or (
                    f_best >= 0.58 and f_margin >= 0.08 and rgb_at_fused >= 0.40
                )

            if fused_ok:
                accepted = True
                final_score = max(f_best, rgb_at_fused)
                final_margin = f_margin
                final_loc = f_loc
                stage = "rgb_grad_fused"

        if not accepted:
            raise LocalizationError(
                "weak_texture",
                f"Registration rejected: score={best_val:.3f}, second={second_val:.3f}, margin={margin:.3f}",
            )

        atlas_x = (final_loc[0] + anchor_in_view_x * tpl_w) / self.atlas_downsample
        atlas_y = (final_loc[1] + anchor_in_view_y * tpl_h) / self.atlas_downsample
        coarse = GridPoint(
            col=atlas_meta.grid_at_pixel_zero.col + atlas_x / atlas_meta.pixels_per_cell,
            row=atlas_meta.grid_at_pixel_zero.row + atlas_y / atlas_meta.pixels_per_cell,
        )
        if perspective_grid is not None:
            refined = perspective_grid.project(anchor_uv)
            return RegistrationResult(
                point=refined,
                score=final_score,
                second_peak_margin=final_margin,
                error_cells=0.35,
                used_perspective_grid=True,
                stage=stage,
            )
        return RegistrationResult(
            point=coarse,
            score=final_score,
            second_peak_margin=final_margin,
            error_cells=0.60,
            used_perspective_grid=False,
            stage=stage,
        )

    def try_resolve_from_grid_diff(
        self,
        no_grid_bgr: Frame,
        grid_bgr: Frame,
        atlas_bgr: Frame,
        atlas_meta: AtlasMeta,
        projection: MaxZoomProjection,
        anchor_uv: Uv,
        *,
        nameplate_box: UvRect | None = None,
        prior_cell: GridPoint | None = None,
        max_prior_radius_cells: float | None = None,
        search_bounds: MapSearchBounds | None = None,
        world_size_cells: tuple[float, float] | None = None,
        is_plausible_cell: Callable[[int, int], bool] | None = None,
    ) -> RegistrationResult | None:
        """Stage 3：由 `(plain, grid)` 锁死亚块偏移 `(col % 16, row % 16)`，仅在稀疏 16 格周期候选 chunk 枚举打分。"""
        if no_grid_bgr.size == 0 or grid_bgr.size == 0 or atlas_bgr.size == 0:
            return None
        fh, fw = int(no_grid_bgr.shape[0]), int(no_grid_bgr.shape[1])
        if not projection.matches_viewport(fw, fh):
            return None
        if not math.isfinite(atlas_meta.pixels_per_cell) or atlas_meta.pixels_per_cell <= 0.0:
            return None

        exp_dx = (self.CHUNK_CELLS * atlas_meta.pixels_per_cell) / projection.atlas_pixels_per_screen_width
        exp_dy = (self.CHUNK_CELLS * atlas_meta.pixels_per_cell) / (
            projection.atlas_pixels_per_screen_height * projection.scale_y_ratio
        )
        lines = self.try_extract_grid_diff_lines(
            no_grid_bgr, grid_bgr, expected_delta_x_norm=exp_dx, expected_delta_y_norm=exp_dy
        )
        if lines is None:
            return None

        mid_y = (lines.y0_norm + lines.y1_norm) * 0.5
        dx = (lines.x1_intercept_norm + lines.x1_slope_per_y_norm * mid_y) - (
            lines.x0_intercept_norm + lines.x0_slope_per_y_norm * mid_y
        )
        dy = lines.y1_norm - lines.y0_norm
        if not (0.72 <= dx / exp_dx <= 1.28 and 0.72 <= dy / exp_dy <= 1.28):
            return None

        rel_fit = PerspectiveGridFit(
            col0=0.0,
            col_span=float(self.CHUNK_CELLS),
            x0_intercept_norm=lines.x0_intercept_norm,
            x0_slope_per_y_norm=lines.x0_slope_per_y_norm,
            x1_intercept_norm=lines.x1_intercept_norm,
            x1_slope_per_y_norm=lines.x1_slope_per_y_norm,
            row0=0.0,
            row1=float(self.CHUNK_CELLS),
            y0_norm=lines.y0_norm,
            y1_norm=lines.y1_norm,
        )
        try:
            rel = rel_fit.project(anchor_uv)
        except LocalizationError:
            return None
        if not (math.isfinite(rel.col) and math.isfinite(rel.row)):
            return None

        view_rect = _try_pixel_rect(fw, fh, self.REGISTRATION_VIEW_ROI)
        if view_rect is None:
            return None
        view_crop, _ = self._prepare_masked_view(no_grid_bgr, view_rect, nameplate_box)
        work_pair = self._build_work_mats(atlas_bgr, view_crop, view_rect, fw, fh, projection)
        if work_pair is None:
            return None
        work_atlas, template = work_pair
        tpl_h, tpl_w = template.shape[:2]
        vx, vy, vw, vh = view_rect
        anchor_in_view_x = (anchor_uv[0] * fw - vx) / float(vw)
        anchor_in_view_y = (anchor_uv[1] * fh - vy) / float(vh)

        rgb_scores, allowed = self._compute_masked_scores(
            work_atlas, template, atlas_meta, anchor_in_view_x, anchor_in_view_y, search_bounds
        )
        atlas_grad = self._compute_gradient_feature(work_atlas)
        tpl_grad = self._compute_gradient_feature(template)
        grad_scores = cv2.matchTemplate(atlas_grad, tpl_grad, cv2.TM_CCOEFF_NORMED).astype(np.float32)
        grad_scores = np.where(np.isfinite(grad_scores), grad_scores, -1.0).astype(np.float32)
        self._mask_outside_rect(grad_scores, allowed)

        world_w = (
            float(world_size_cells[0])
            if world_size_cells is not None
            else float(atlas_meta.width_cells or (atlas_bgr.shape[1] / atlas_meta.pixels_per_cell))
        )
        world_h = (
            float(world_size_cells[1])
            if world_size_cells is not None
            else float(atlas_meta.height_cells or (atlas_bgr.shape[0] / atlas_meta.pixels_per_cell))
        )
        min_col, max_col = 0.0, world_w - 1.0
        min_row, max_row = 0.0, world_h - 1.0
        if search_bounds is not None and search_bounds.is_valid:
            min_col = max(min_col, search_bounds.min_col)
            max_col = min(max_col, search_bounds.max_col)
            min_row = max(min_row, search_bounds.min_row)
            max_row = min(max_row, search_bounds.max_row)
        if prior_cell is not None and max_prior_radius_cells is not None and math.isfinite(max_prior_radius_cells) and max_prior_radius_cells > 0.0:
            min_col = max(min_col, prior_cell.col - max_prior_radius_cells - 1.0)
            max_col = min(max_col, prior_cell.col + max_prior_radius_cells + 1.0)
            min_row = max(min_row, prior_cell.row - max_prior_radius_cells - 1.0)
            max_row = min(max_row, prior_cell.row + max_prior_radius_cells + 1.0)
        if max_col < min_col or max_row < min_row:
            return None

        kx_min = int(math.ceil((min_col - rel.col) / self.CHUNK_CELLS))
        kx_max = int(math.floor((max_col - rel.col) / self.CHUNK_CELLS))
        ky_min = int(math.ceil((min_row - rel.row) / self.CHUNK_CELLS))
        ky_max = int(math.floor((max_row - rel.row) / self.CHUNK_CELLS))

        ax, ay, aw, ah = allowed
        cells_to_px = atlas_meta.pixels_per_cell * self.atlas_downsample
        candidates: list[_GridChunkCandidate] = []
        for ky in range(ky_min, ky_max + 1):
            cand_row = ky * self.CHUNK_CELLS + rel.row
            if not (min_row <= cand_row <= max_row):
                continue
            for kx in range(kx_min, kx_max + 1):
                cand_col = kx * self.CHUNK_CELLS + rel.col
                if not (min_col <= cand_col <= max_col):
                    continue
                dist_to_prior = (
                    math.hypot(cand_col - prior_cell.col, cand_row - prior_cell.row)
                    if prior_cell is not None
                    else float("nan")
                )
                if (
                    prior_cell is not None
                    and max_prior_radius_cells is not None
                    and dist_to_prior > max_prior_radius_cells + 1.0
                ):
                    continue

                tx = int(round((cand_col - atlas_meta.grid_at_pixel_zero.col) * cells_to_px - anchor_in_view_x * tpl_w))
                ty = int(round((cand_row - atlas_meta.grid_at_pixel_zero.row) * cells_to_px - anchor_in_view_y * tpl_h))
                if tx < -2 or ty < -2 or tx >= rgb_scores.shape[1] + 2 or ty >= rgb_scores.shape[0] + 2:
                    continue
                sx0 = max(ax, tx - 2)
                sy0 = max(ay, ty - 2)
                sx1 = min(ax + aw, tx + 3)
                sy1 = min(ay + ah, ty + 3)
                if sx1 <= sx0 or sy1 <= sy0:
                    continue

                rgb_max = float(np.max(rgb_scores[sy0:sy1, sx0:sx1]))
                grad_max = float(np.max(grad_scores[sy0:sy1, sx0:sx1]))
                if not math.isfinite(rgb_max):
                    rgb_max = -1.0
                if not math.isfinite(grad_max):
                    grad_max = -1.0
                fused = 0.55 * rgb_max + 0.45 * grad_max
                rank = fused
                if prior_cell is not None:
                    norm_dist = dist_to_prior / max(8.0, float(max_prior_radius_cells or 16.0))
                    rank -= self.PRIOR_DISTANCE_PENALTY_WEIGHT * (norm_dist ** 2)
                elif search_bounds is not None and search_bounds.coarse_center is not None:
                    dist_center = math.hypot(
                        cand_col - search_bounds.coarse_center.col,
                        cand_row - search_bounds.coarse_center.row,
                    )
                    rank -= 0.03 * min(1.0, dist_center / 64.0)

                if is_plausible_cell is not None:
                    ic = max(0, min(max(0, int(math.floor(world_w)) - 1), int(round(cand_col))))
                    ir = max(0, min(max(0, int(math.floor(world_h)) - 1), int(round(cand_row))))
                    if not is_plausible_cell(ic, ir):
                        rank -= self.OCEAN_IMPLAUSIBLE_PENALTY

                candidates.append(_GridChunkCandidate(kx, ky, cand_col, cand_row, rgb_max, grad_max, fused, rank, dist_to_prior))

        if not candidates:
            return None
        candidates.sort(key=lambda c: c.rank, reverse=True)
        best = candidates[0]
        second = candidates[1] if len(candidates) > 1 else None
        rank_margin = (best.rank - second.rank) if second is not None else 0.25

        if prior_cell is not None:
            prior_rad = float(max_prior_radius_cells or 16.0)
            single_close = (
                len(candidates) == 1
                and best.dist_to_prior <= min(prior_rad, 10.5)
                and (best.fused >= 0.22 or best.rgb >= 0.22 or best.grad >= 0.25)
            )
            multi_clear = (best.fused >= 0.28 or best.rgb >= 0.30 or best.grad >= 0.30) and (
                second is None
                or rank_margin >= 0.025
                or (best.dist_to_prior <= 6.5 and best.fused >= second.fused - 0.03)
            )
            accepted = single_close or multi_clear
        else:
            accepted = (best.fused >= 0.34 or (best.rgb >= 0.35 and best.grad >= 0.28)) and (
                second is None or rank_margin >= 0.035
            )
        if not accepted:
            return None

        fit = PerspectiveGridFit(
            col0=float(best.kx * self.CHUNK_CELLS),
            col_span=float(self.CHUNK_CELLS),
            x0_intercept_norm=lines.x0_intercept_norm,
            x0_slope_per_y_norm=lines.x0_slope_per_y_norm,
            x1_intercept_norm=lines.x1_intercept_norm,
            x1_slope_per_y_norm=lines.x1_slope_per_y_norm,
            row0=float(best.ky * self.CHUNK_CELLS),
            row1=float((best.ky + 1) * self.CHUNK_CELLS),
            y0_norm=lines.y0_norm,
            y1_norm=lines.y1_norm,
        )
        resolved = fit.project(anchor_uv)
        return RegistrationResult(
            point=resolved,
            score=max(best.rgb, best.fused),
            second_peak_margin=max(0.0, rank_margin),
            error_cells=0.35 if prior_cell is not None else 0.45,
            used_perspective_grid=True,
            stage="grid_diff",
        )

    def register_with_grid_diff(
        self,
        plain_frame_bgr: Frame,
        atlas_bgr: Frame,
        atlas_meta: AtlasMeta,
        anchor_uv: Uv,
        *,
        grid_frame_bgr: Frame | None = None,
        projection: MaxZoomProjection | None = None,
        nameplate_box: UvRect | None = None,
        prior_cell: GridPoint | None = None,
        max_prior_radius_cells: float | None = None,
        search_bounds: MapSearchBounds | None = None,
        world_size_cells: tuple[float, float] | None = None,
        is_plausible_cell: Callable[[int, int], bool] | None = None,
        horizontal_scale: float = 1.0,
        vertical_scale: float = 1.0,
    ) -> RegistrationResult:
        """统一三级配准入口：优先单尺度 RGB/梯度融合，并利用可选 `grid_frame_bgr` 精修或 Stage 3 兜底。"""
        fh, fw = int(plain_frame_bgr.shape[0]), int(plain_frame_bgr.shape[1])
        base_proj = projection or self.build_aspect_normalized_default_projection(
            fw, fh, atlas_meta, horizontal_scale=horizontal_scale, vertical_scale=vertical_scale
        )
        active_proj = base_proj
        if grid_frame_bgr is not None:
            calibrated = self.try_calibrate_projection_from_grid_diff(
                plain_frame_bgr, grid_frame_bgr, atlas_meta, reference_projection=base_proj
            )
            if calibrated is not None:
                active_proj = calibrated

        try:
            coarse = self.register(
                plain_frame_bgr,
                atlas_bgr,
                atlas_meta,
                active_proj,
                anchor_uv,
                nameplate_box=nameplate_box,
                prior_cell=prior_cell,
                max_prior_radius_cells=max_prior_radius_cells,
                search_bounds=search_bounds,
            )
        except LocalizationError as exc:
            if exc.reason != "weak_texture" or grid_frame_bgr is None:
                raise
            resolved = self.try_resolve_from_grid_diff(
                plain_frame_bgr,
                grid_frame_bgr,
                atlas_bgr,
                atlas_meta,
                active_proj,
                anchor_uv,
                nameplate_box=nameplate_box,
                prior_cell=prior_cell,
                max_prior_radius_cells=max_prior_radius_cells,
                search_bounds=search_bounds,
                world_size_cells=world_size_cells,
                is_plausible_cell=is_plausible_cell,
            )
            if resolved is not None:
                return resolved
            if prior_cell is not None and max_prior_radius_cells is not None:
                quad_resolved = self.try_resolve_from_grid_diff(
                    plain_frame_bgr,
                    grid_frame_bgr,
                    atlas_bgr,
                    atlas_meta,
                    active_proj,
                    anchor_uv,
                    nameplate_box=nameplate_box,
                    prior_cell=None,
                    max_prior_radius_cells=None,
                    search_bounds=search_bounds,
                    world_size_cells=world_size_cells,
                    is_plausible_cell=is_plausible_cell,
                )
                if quad_resolved is not None:
                    return quad_resolved
            raise

        if grid_frame_bgr is not None:
            # 直接基于已收敛 coarse.point 与单尺度投影做线性平移映射，避免在紧先验半径下重跑 register 被截断或抛错丢弃 coarse。
            span_cols = active_proj.atlas_pixels_per_screen_width / atlas_meta.pixels_per_cell
            span_rows = (
                active_proj.atlas_pixels_per_screen_height
                * active_proj.scale_y_ratio
                / atlas_meta.pixels_per_cell
            )
            exp_dx = self.CHUNK_CELLS / span_cols if span_cols > 1e-6 else None
            exp_dy = self.CHUNK_CELLS / span_rows if span_rows > 1e-6 else None

            def _coarse_project(uv: Uv) -> GridPoint:
                return GridPoint(
                    col=coarse.point.col + (uv[0] - anchor_uv[0]) * span_cols,
                    row=coarse.point.row + (uv[1] - anchor_uv[1]) * span_rows,
                )

            try:
                fit = self.try_fit_grid_diff(
                    plain_frame_bgr,
                    grid_frame_bgr,
                    _coarse_project,
                    expected_delta_x_norm=exp_dx,
                    expected_delta_y_norm=exp_dy,
                )
                if fit is not None:
                    return RegistrationResult(
                        point=fit.project(anchor_uv),
                        score=coarse.score,
                        second_peak_margin=coarse.second_peak_margin,
                        error_cells=0.35,
                        used_perspective_grid=True,
                        stage=coarse.stage,
                    )
            except LocalizationError:
                return coarse
        return coarse

    @staticmethod
    def _find_peaks(profile: NDArray[np.float64], count: int, span: int) -> list[tuple[int, float]]:
        work = profile.copy()
        peaks: list[tuple[int, float]] = []
        n = len(work)
        if n == 0:
            return peaks
        for _ in range(count):
            best_idx = int(np.argmax(work))
            best_val = float(work[best_idx])
            if best_val <= 0.0:
                break
            peaks.append((best_idx, best_val))
            lo = max(0, best_idx - span)
            hi = min(n, best_idx + span + 1)
            work[lo:hi] = 0.0
        return peaks

    @staticmethod
    def _refine_centroid(profile: NDArray[np.float64], center: int, radius: int) -> float:
        lo = max(0, center - radius)
        hi = min(len(profile) - 1, center + radius)
        seg = profile[lo : hi + 1]
        median = float(np.sort(seg)[len(seg) // 2])
        weights = np.maximum(0.0, seg - median) ** 2
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            return float(center) + 0.5
        indices = np.arange(lo, hi + 1, dtype=np.float64)
        return float(np.sum(indices * weights) / w_sum) + 0.5

    @staticmethod
    def _select_best_adjacent_pair(sorted_positions: Sequence[float], expected_spacing_px: float | None) -> tuple[float, float]:
        if len(sorted_positions) <= 2 or expected_spacing_px is None or expected_spacing_px <= 1.0:
            return (float(sorted_positions[0]), float(sorted_positions[1]))
        best_err = float("inf")
        best_pair = (float(sorted_positions[0]), float(sorted_positions[1]))
        for i in range(len(sorted_positions)):
            for j in range(i + 1, len(sorted_positions)):
                d = sorted_positions[j] - sorted_positions[i]
                err = abs(d - expected_spacing_px)
                if err < best_err:
                    best_err = err
                    best_pair = (float(sorted_positions[i]), float(sorted_positions[j]))
        return best_pair

    @staticmethod
    def _select_best_peak_pair(
        sorted_peaks: Sequence[tuple[int, float]], expected_spacing_px: float | None
    ) -> list[tuple[int, float]]:
        if len(sorted_peaks) <= 2:
            return list(sorted_peaks)
        if expected_spacing_px is None or expected_spacing_px <= 1.0:
            top2 = sorted(sorted_peaks, key=lambda p: p[1], reverse=True)[:2]
            return sorted(top2, key=lambda p: p[0])
        best_score = float("-inf")
        best_pair = [sorted_peaks[0], sorted_peaks[1]]
        for i in range(len(sorted_peaks)):
            for j in range(i + 1, len(sorted_peaks)):
                d = sorted_peaks[j][0] - sorted_peaks[i][0]
                rel_err = abs(d - expected_spacing_px) / expected_spacing_px
                score = (sorted_peaks[i][1] + sorted_peaks[j][1]) - rel_err * 20.0
                if score > best_score:
                    best_score = score
                    best_pair = [sorted_peaks[i], sorted_peaks[j]]
        return best_pair

    @staticmethod
    def _fit_line(pts: Sequence[tuple[float, float]]) -> tuple[float, float]:
        mean_y = sum(p[0] for p in pts) / len(pts)
        mean_x = sum(p[1] for p in pts) / len(pts)
        num = sum((y - mean_y) * (x - mean_x) for y, x in pts)
        den = sum((y - mean_y) ** 2 for y, _ in pts)
        slope = (num / den) if abs(den) > 1e-12 else 0.0
        intercept = mean_x - slope * mean_y
        return (float(intercept), float(slope))


# ---------------------------------------------------------------------------
# 5. GridDiffCalibrator：接入 positioning.py 注册表的统一校准器
# ---------------------------------------------------------------------------


class GridDiffCalibrator:
    """二阶段 + 16×16 网格差 + 高台视差补偿实时定位校准器（`mode = "grid_diff"`）。"""

    mode: str = "grid_diff"

    def __init__(
        self,
        *,
        zoom_reader: MapZoomReader | None = None,
        registration: AtlasRegistration | None = None,
    ) -> None:
        self.zoom_reader = zoom_reader if zoom_reader is not None else MapZoomReader()
        self.registration = registration if registration is not None else AtlasRegistration()

    def _capture_grid_toggle_pair(self, runtime: Any, plain_frame: Frame, *, settle_s: float = 0.42) -> Frame | None:
        click_fn = getattr(runtime, "click", None)
        capture_fn = getattr(runtime, "capture", None)
        if not callable(click_fn) or not callable(capture_fn):
            return None
        fh, fw = int(plain_frame.shape[0]), int(plain_frame.shape[1])
        eff_hs = min(1.0, max(0.4, float(horizontal_scale_of(runtime))))
        eff_vs = vertical_scale_of(runtime)
        ref_x = MapZoomReader.LOAD_GRID_TOGGLE_POINT[0] * fw
        ref_y = MapZoomReader.LOAD_GRID_TOGGLE_POINT[1] * fh
        tx = int(round(fw - (fw - ref_x) * eff_hs)) if eff_hs < 0.999 else int(round(ref_x))
        ty = int(round(ref_y * eff_vs)) if eff_vs < 0.999 else int(round(ref_y))
        try:
            with ReversibleActionGuard(
                apply=lambda: click_fn(tx, ty),
                restore=lambda: click_fn(tx, ty),
                is_cancelled=lambda: bool(getattr(runtime, "stopped", False)),
            ):
                sleep_fn = getattr(runtime, "sleep", None)
                if callable(sleep_fn):
                    sleep_fn(settle_s)
                grid_frame = capture_fn()
                return grid_frame if (grid_frame is not None and getattr(grid_frame, "size", 0) > 0) else None
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception:
            return None

    @staticmethod
    def _resolve_store_and_candidates(
        *,
        cache_root: Path | str | None,
        island_id: str,
        coord_mapper: IslandCoordinateMapper | None,
        target_name: str | None,
    ) -> tuple[IslandCacheStore | None, list[str], str | None]:
        eff_cache_root: Path | None = Path(cache_root) if cache_root is not None else None
        if eff_cache_root is None:
            try:
                from obsyc.agent.runtime_paths import data_directory
                from obsyc.paths import app_root

                candidate = data_directory(app_root()) / "cache" / "islands"
                if candidate.is_dir():
                    eff_cache_root = candidate
            except Exception:
                eff_cache_root = None
        store = IslandCacheStore(eff_cache_root) if eff_cache_root is not None else None
        want = str(island_id or (coord_mapper.island_id if coord_mapper is not None else "") or "").strip()
        cids = [want] if want else (list(reversed(store.list_island_ids())) if store is not None else [])
        self_name = (
            str(target_name or "").strip()
            or (str(load_player_name(store.root) or "").strip() if store is not None else "")
            or None
        )
        return (store, cids, self_name)

    @staticmethod
    def _capture_player_frame(
        runtime: Any,
        *,
        self_name: str | None,
        max_steps: int,
        ensure_map_open: bool,
        zoom_max: bool,
        plain_frame: Frame | None,
        anchor_uv: Uv | None,
        nameplate_box: UvRect | None,
    ) -> dict[str, Any] | None:
        opened_here = False
        frame = plain_frame
        eff_anchor = anchor_uv
        eff_player_anchor = anchor_uv
        eff_phase_anchor = anchor_uv
        eff_phase_row_offset = 1.0
        eff_plate_box = nameplate_box
        min_zoom_frame: Frame | None = None
        min_zoom_player_uv: Uv | None = None
        yaw_deg: float | None = None
        cardinal8: str | None = None
        pan_steps = 0

        if frame is None:
            if ensure_map_open:
                f0 = runtime.capture()
                if not is_map_visible(runtime, f0):
                    if not open_map_session(runtime, is_map_open_fn=is_map_visible):
                        return None
                    opened_here = True
            summary = locate_player_on_map_closed_loop(
                runtime,
                target_name=self_name,
                max_steps=max_steps,
                ensure_map_open=False,
                close_on_finish=False,
                enable_ocr=bool(self_name),
                settle_s=0.18,
                zoom_max_after_found=zoom_max,
            )
            frame = summary.frame
            pan_steps = int(summary.pan_steps)
            det = summary.detection
            min_zoom_frame = summary.min_zoom_frame
            min_zoom_player_uv = summary.min_zoom_player_uv
            eff_hs_cap = horizontal_scale_of(runtime)
            eff_vs_cap = vertical_scale_of(runtime)
            if "recovered_zoomed_in_view" in str(summary.message or ""):
                fresh = runtime.capture()
                if fresh is not None and getattr(fresh, "size", 0) > 0:
                    frame = fresh
                    loc_f = locate_map_player(frame, horizontal_scale=eff_hs_cap, vertical_scale=eff_vs_cap)
                    det = loc_f.primary if loc_f.state == MapPlayerLocateState.IN_VIEW else None
            if frame is None:
                return None
            fh, fw = int(frame.shape[0]), int(frame.shape[1])
            if det is None:
                loc = locate_map_player(frame, horizontal_scale=eff_hs_cap, vertical_scale=eff_vs_cap)
                det = loc.primary if loc.state == MapPlayerLocateState.IN_VIEW else None
            if det is None:
                return None
            if (
                det.source == "nameplate_only_arrow_occluded"
                and det.orange_arrow is None
                and not (self_name and det.name_text and self_name in det.name_text)
            ):
                return None
            fx, fy = det.effective_foot_pos
            eff_anchor = (float(fx) / float(fw), float(fy) / float(fh))
            px_c, py_c = det.player_pos
            eff_player_anchor = (float(px_c) / float(fw), float(py_c) / float(fh))
            if det.nameplate_bbox is not None:
                px, py, pw, ph = det.nameplate_bbox
                plate_cx, plate_cy = _refine_nameplate_subpixel_center(frame, det.nameplate_bbox)
                max_x_diff = 16.0 * (float(fh) / 720.0)
                eff_px = float(px_c) if abs(plate_cx - float(px_c)) > max_x_diff else plate_cx
                eff_foot_py = min(
                    float(fh - 1),
                    plate_cy + PHASE_LOCK_NAMEPLATE_FOOT_DY_NORM * eff_vs_cap * float(fh),
                )
                eff_phase_anchor = (eff_px / float(fw), eff_foot_py / float(fh))
                eff_phase_row_offset = 0.0
                if eff_plate_box is None:
                    eff_plate_box = (
                        max(0.0, px / float(fw)),
                        max(0.0, py / float(fh)),
                        min(1.0, (px + pw) / float(fw)),
                        min(1.0, (py + ph) / float(fh)),
                    )
            else:
                eff_phase_anchor = eff_player_anchor
                eff_phase_row_offset = 1.0
            if det.orange_arrow is not None:
                yaw_deg = float(det.orange_arrow.compass_heading_deg)
                cardinal8 = angle_to_cardinal8(det.orange_arrow.facing_angle_deg)

        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        eff_anchor = eff_anchor if eff_anchor is not None else (0.50, 0.43)
        eff_player_anchor = eff_player_anchor if eff_player_anchor is not None else eff_anchor
        eff_phase_anchor = eff_phase_anchor if eff_phase_anchor is not None else eff_player_anchor
        return {
            "frame": frame,
            "opened_here": opened_here,
            "eff_anchor": eff_anchor,
            "eff_phase_anchor": eff_phase_anchor,
            "eff_phase_row_offset": eff_phase_row_offset,
            "eff_plate_box": eff_plate_box,
            "min_zoom_frame": min_zoom_frame,
            "min_zoom_player_uv": min_zoom_player_uv,
            "yaw_deg": yaw_deg,
            "cardinal8": cardinal8,
            "pan_steps": pan_steps,
        }

    def _try_hot_phase_lock(
        self,
        *,
        frame: Frame,
        eff_grid_frame: Frame,
        cap: dict[str, Any],
        phase_mapper: IslandCoordinateMapper,
        direct_prior: GridPoint,
        eff_hs: float,
        eff_vs: float = 1.0,
        zoom_reading: MapZoomReading,
    ) -> PlayerPosition3D | None:
        elev_prior_m = 0.0
        if phase_mapper.elevation_provider is not None:
            ez, _, _ = phase_mapper.elevation_provider.sample_elevation(direct_prior.col, direct_prior.row)
            if ez is not None and math.isfinite(float(ez)):
                elev_prior_m = max(-1.5, min(8.0, float(ez)))
        pl_res = resolve_phase_lock_without_atlas(
            frame,
            eff_grid_frame,
            cap["eff_phase_anchor"],
            prior_cell=direct_prior,
            world_grid=phase_mapper.world_grid,
            elevation_m=elev_prior_m,
            row_offset_cells=cap["eff_phase_row_offset"],
            horizontal_scale=eff_hs,
            vertical_scale=eff_vs,
        )
        if pl_res is None:
            return None
        if phase_mapper.elevation_provider is not None:
            ez2, _, _ = phase_mapper.elevation_provider.sample_elevation(pl_res.point.col, pl_res.point.row)
            if ez2 is not None and math.isfinite(float(ez2)):
                ez2_clamped = max(-1.5, min(8.0, float(ez2)))
                if abs(ez2_clamped - elev_prior_m) > 0.20:
                    pl_res2 = resolve_phase_lock_without_atlas(
                        frame,
                        eff_grid_frame,
                        cap["eff_phase_anchor"],
                        prior_cell=direct_prior,
                        world_grid=phase_mapper.world_grid,
                        elevation_m=ez2_clamped,
                        row_offset_cells=cap["eff_phase_row_offset"],
                        horizontal_scale=eff_hs,
                        vertical_scale=eff_vs,
                    )
                    if pl_res2 is not None:
                        pl_res = pl_res2

        chunk_wrap_healed = False
        if phase_mapper.elevation_provider is not None:
            local_bounds = MapSearchBounds(
                min_col=max(0.0, pl_res.point.col - 22.0),
                max_col=min(float(phase_mapper.world_grid.width - 1), pl_res.point.col + 22.0),
                min_row=max(0.0, pl_res.point.row - 22.0),
                max_row=min(float(phase_mapper.world_grid.height - 1), pl_res.point.row + 22.0),
            )
            local_chk = resolve_cold_start_phase_lock_without_atlas(
                frame,
                eff_grid_frame,
                cap["eff_phase_anchor"],
                world_grid=phase_mapper.world_grid,
                elevation_provider=phase_mapper.elevation_provider,
                row_offset_cells=cap["eff_phase_row_offset"],
                horizontal_scale=eff_hs,
                vertical_scale=eff_vs,
                search_bounds=local_bounds,
            )
            if (
                local_chk is not None
                and local_chk.score >= 0.56
                and local_chk.second_peak_margin >= 0.12
                and math.hypot(local_chk.point.col - pl_res.point.col, local_chk.point.row - pl_res.point.row) >= 8.0
            ):
                pl_res = local_chk
                chunk_wrap_healed = True

            tc_chk = getattr(phase_mapper.elevation_provider, "terrain_code", None)
            if tc_chk is not None and tc_chk.ndim == 2:
                th_c, tw_c = int(tc_chk.shape[0]), int(tc_chk.shape[1])
                wg_w = max(1, int(phase_mapper.world_grid.width))
                wg_h = max(1, int(phase_mapper.world_grid.height))
                ci_c = int(math.floor(pl_res.point.col * float(tw_c) / float(wg_w)))
                ri_c = int(math.floor(pl_res.point.row * float(th_c) / float(wg_h)))
                if 0 <= ri_c < th_c and 0 <= ci_c < tw_c:
                    patch_tc = tc_chk[max(0, ri_c - 1) : min(th_c, ri_c + 2), max(0, ci_c - 1) : min(tw_c, ci_c + 2)]
                    if patch_tc.size > 0 and bool(np.all(patch_tc == TERRAIN_WATER_DEEP)):
                        return None

        return phase_mapper.cell_to_position3d(
            pl_res.point.col,
            pl_res.point.row,
            yaw_deg=cap["yaw_deg"],
            yaw_known=(cap["yaw_deg"] is not None),
            calibration_mode=self.mode,
            source="grid_diff:phase_lock",
            confidence=float(pl_res.score),
            timestamp=time.time(),
            meta={
                "swipes_used": cap["pan_steps"],
                "opened_map_here": cap["opened_here"],
                "cardinal8": cap["cardinal8"],
                "zoom_fraction": zoom_reading.fraction,
                "zoom_endpoint": zoom_reading.endpoint.value,
                "registration_stage": pl_res.stage,
                "used_perspective_grid": True,
                "error_cells": round(float(pl_res.error_cells), 3),
                "zero_atlas_phase_lock": True,
                "chunk_wrap_healed": chunk_wrap_healed,
            },
        )

    def _try_cold_phase_lock(
        self,
        runtime: Any,
        *,
        frame: Frame,
        eff_grid_frame: Frame,
        cap: dict[str, Any],
        phase_mapper: IslandCoordinateMapper,
        eff_hs: float,
        eff_vs: float = 1.0,
        zoom_reading: MapZoomReading,
        allow_live_pan: bool,
    ) -> PlayerPosition3D | None:
        if phase_mapper.elevation_provider is None:
            return None
        cold_res = resolve_cold_start_phase_lock_without_atlas(
            frame,
            eff_grid_frame,
            cap["eff_phase_anchor"],
            world_grid=phase_mapper.world_grid,
            elevation_provider=phase_mapper.elevation_provider,
            row_offset_cells=cap["eff_phase_row_offset"],
            horizontal_scale=eff_hs,
            vertical_scale=eff_vs,
            search_bounds=None,
            min_zoom_frame=cap["min_zoom_frame"],
            min_zoom_player_uv=cap["min_zoom_player_uv"],
        )
        if (
            cold_res is None
            and allow_live_pan
            and callable(getattr(runtime, "hold_key", None))
            and callable(getattr(runtime, "capture", None))
            and not getattr(runtime, "stopped", False)
        ):
            fit0 = extract_green_grid_perspective_fit(
                frame,
                eff_grid_frame,
                horizontal_scale=eff_hs,
                vertical_scale=eff_vs,
                anchor_uv=cap["eff_phase_anchor"],
            )
            if fit0 is not None:
                fh_p, fw_p = int(frame.shape[0]), int(frame.shape[1])
                y_mid = 0.5 * (fit0.y0_norm + fit0.y1_norm)
                x0_mid = fit0.x0_intercept_norm + fit0.x0_slope_per_y_norm * y_mid
                x1_mid = fit0.x1_intercept_norm + fit0.x1_slope_per_y_norm * y_mid
                ppc_x = max(6.0, abs(x1_mid - x0_mid) * fw_p / 16.0)
                ppc_y = max(6.0, abs(fit0.y1_norm - fit0.y0_norm) * fh_p / 16.0)
                x0_c, x1_c = int(fw_p * 0.18), int(fw_p * 0.84)
                y0_c, y1_c = int(fh_p * 0.14), int(fh_p * 0.66)
                prev_g = cv2.cvtColor(frame[y0_c:y1_c, x0_c:x1_c], cv2.COLOR_BGR2GRAY).astype(np.float32)
                win_han = cv2.createHanningWindow((x1_c - x0_c, y1_c - y0_c), cv2.CV_32F)
                extra_views: list[tuple[Frame, float, float]] = []
                cum_du, cum_dv = 0.0, 0.0
                for pan_act, pan_dur in (
                    ("backward", 0.34),
                    ("backward", 0.34),
                    ("left", 0.34),
                    ("left", 0.34),
                    ("forward", 0.42),
                    ("forward", 0.42),
                ):
                    if getattr(runtime, "stopped", False):
                        break
                    runtime.hold_key(pan_act, pan_dur)
                    sleep_fn = getattr(runtime, "sleep", None)
                    if callable(sleep_fn):
                        sleep_fn(0.18)
                    fr_sh = runtime.capture()
                    if fr_sh is None or fr_sh.shape[:2] != (fh_p, fw_p):
                        break
                    cur_g = cv2.cvtColor(fr_sh[y0_c:y1_c, x0_c:x1_c], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    (dx_p, dy_p), resp_p = cv2.phaseCorrelate(prev_g, cur_g, win_han)
                    prev_g = cur_g
                    if resp_p < 0.06 or math.hypot(dx_p, dy_p) < 6.0:
                        continue
                    cum_du -= float(dx_p) / ppc_x
                    cum_dv -= float(dy_p) / ppc_y
                    extra_views.append((fr_sh, cum_du, cum_dv))
                    cold_res = resolve_cold_start_phase_lock_without_atlas(
                        frame,
                        eff_grid_frame,
                        cap["eff_phase_anchor"],
                        world_grid=phase_mapper.world_grid,
                        elevation_provider=phase_mapper.elevation_provider,
                        row_offset_cells=cap["eff_phase_row_offset"],
                        horizontal_scale=eff_hs,
                        vertical_scale=eff_vs,
                        search_bounds=None,
                        min_zoom_frame=cap["min_zoom_frame"],
                        min_zoom_player_uv=cap["min_zoom_player_uv"],
                        extra_views=extra_views,
                    )
                    if cold_res is not None:
                        break
        if cold_res is None:
            return None
        return phase_mapper.cell_to_position3d(
            cold_res.point.col,
            cold_res.point.row,
            yaw_deg=cap["yaw_deg"],
            yaw_known=(cap["yaw_deg"] is not None),
            calibration_mode=self.mode,
            source="grid_diff:cold_phase_lock",
            confidence=float(cold_res.score),
            timestamp=time.time(),
            meta={
                "swipes_used": cap["pan_steps"],
                "opened_map_here": cap["opened_here"],
                "cardinal8": cap["cardinal8"],
                "zoom_fraction": zoom_reading.fraction,
                "zoom_endpoint": zoom_reading.endpoint.value,
                "registration_stage": cold_res.stage,
                "used_perspective_grid": True,
                "second_peak_margin": round(float(cold_res.second_peak_margin), 4),
                "error_cells": round(float(cold_res.error_cells), 3),
                "zero_atlas_phase_lock": True,
                "cold_start": True,
            },
        )

    def _try_register_stitched_atlas(
        self,
        *,
        runtime: Any,
        store: IslandCacheStore,
        cids: list[str],
        coord_mapper: IslandCoordinateMapper | None,
        frame: Frame,
        eff_grid_frame: Frame | None,
        cap: dict[str, Any],
        prior_gp: GridPoint | None,
        predicted_pano_xy: tuple[float, float] | None,
        max_prior_radius_cells: float | None,
        projection: MaxZoomProjection | None,
        eff_hs: float,
        eff_vs: float = 1.0,
        zoom_reading: MapZoomReading,
    ) -> PlayerPosition3D | None:
        for cid in cids:
            if is_synthetic_cache_pano(store.load_meta(cid)):
                continue
            pano_bgr = store.load_pano(cid)
            if pano_bgr is None or pano_bgr.size == 0:
                continue
            mapper = (
                coord_mapper
                if (coord_mapper is not None and (not coord_mapper.island_id or coord_mapper.island_id == cid))
                else IslandCoordinateMapper.from_island_cache(store, cid, runtime=runtime)
            )
            cid_prior_gp = prior_gp
            if cid_prior_gp is None and predicted_pano_xy is not None:
                px_p, py_p = float(predicted_pano_xy[0]), float(predicted_pano_xy[1])
                if math.isfinite(px_p) and math.isfinite(py_p):
                    cu_p, cv_p = mapper.pano_to_cell(px_p, py_p)
                    cid_prior_gp = GridPoint(cu_p, cv_p)
            grid_obj = store.load_grid(cid)
            wg = mapper.world_grid
            atlas_meta = AtlasMeta(
                pixels_per_cell=float(mapper.cell_px),
                width_cells=float(wg.width),
                height_cells=float(wg.height),
            )

            def _layer_at(col: int, row: int) -> int | None:
                if mapper.elevation_provider is None:
                    return None
                _, _, tier = mapper.elevation_provider.sample_elevation(col + 0.5, row + 0.5)
                return elevation_tier_to_parallax_layer(tier)

            atlas_prior = cid_prior_gp
            if cid_prior_gp is not None:
                p_layer = _layer_at(int(round(cid_prior_gp.col)), int(round(cid_prior_gp.row)))
                if p_layer is not None and p_layer > 0:
                    atlas_prior = apply_elevation_parallax(cid_prior_gp.col, cid_prior_gp.row, p_layer)

            is_plausible: Callable[[int, int], bool] | None = None
            if grid_obj is not None and grid_obj.terrain_code is not None:
                tc = grid_obj.terrain_code
                th, tw = tc.shape[:2]
                wg_w = max(1, int(wg.width))
                wg_h = max(1, int(wg.height))

                def _check_land(col: int, row: int) -> bool:
                    sc_col = int(math.floor((float(col) + 0.5) * float(tw) / float(wg_w)))
                    sc_row = int(math.floor((float(row) + 0.5) * float(th) / float(wg_h)))
                    if 0 <= sc_row < th and 0 <= sc_col < tw:
                        return int(tc[sc_row, sc_col]) != TERRAIN_WATER_DEEP
                    return True

                is_plausible = _check_land

            try:
                reg = self.registration.register_with_grid_diff(
                    frame,
                    pano_bgr,
                    atlas_meta,
                    cap["eff_anchor"],
                    grid_frame_bgr=eff_grid_frame,
                    projection=projection,
                    nameplate_box=cap["eff_plate_box"],
                    prior_cell=atlas_prior,
                    max_prior_radius_cells=max_prior_radius_cells,
                    search_bounds=None,
                    world_size_cells=(float(wg.width), float(wg.height)),
                    is_plausible_cell=is_plausible,
                    horizontal_scale=eff_hs,
                    vertical_scale=eff_vs,
                )
            except LocalizationError:
                continue

            final_pt, resolved_layer = resolve_with_elevation_parallax(
                reg.point,
                layer_at=_layer_at,
                used_perspective_grid=reg.used_perspective_grid,
                prior=cid_prior_gp,
                grid_height=wg.height,
            )
            return mapper.cell_to_position3d(
                final_pt.col,
                final_pt.row,
                yaw_deg=cap["yaw_deg"],
                yaw_known=(cap["yaw_deg"] is not None),
                calibration_mode=self.mode,
                source=f"grid_diff:{reg.stage}",
                confidence=max(0.0, min(1.0, float(reg.score))),
                timestamp=time.time(),
                meta={
                    "swipes_used": cap["pan_steps"],
                    "opened_map_here": cap["opened_here"],
                    "cardinal8": cap["cardinal8"],
                    "zoom_fraction": zoom_reading.fraction,
                    "zoom_endpoint": zoom_reading.endpoint.value,
                    "registration_stage": reg.stage,
                    "used_perspective_grid": reg.used_perspective_grid,
                    "second_peak_margin": round(float(reg.second_peak_margin), 4),
                    "error_cells": round(float(reg.error_cells), 3),
                    "parallax_layer": resolved_layer,
                    "quadrant": None,
                },
            )
        return None

    def calibrate(
        self,
        runtime: Any,
        *,
        cache_root: Path | str | None = None,
        island_id: str = "",
        ensure_map_open: bool = True,
        close_on_finish: bool = True,
        coord_mapper: IslandCoordinateMapper | None = None,
        target_name: str | None = None,
        max_steps: int = 16,
        zoom_max: bool = True,
        prior_cell: tuple[float, float] | GridPoint | None = None,
        max_prior_radius_cells: float | None = None,
        toggle_load_grid: bool = True,
        plain_frame: Frame | None = None,
        grid_frame: Frame | None = None,
        anchor_uv: Uv | None = None,
        nameplate_box: UvRect | None = None,
        projection: MaxZoomProjection | None = None,
        predicted_pano_xy: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> PlayerPosition3D | None:
        del kwargs
        store, cids, self_name = self._resolve_store_and_candidates(
            cache_root=cache_root,
            island_id=island_id,
            coord_mapper=coord_mapper,
            target_name=target_name,
        )
        active_uid = resolve_active_cache_uid(runtime)
        if store is not None and cids:
            cids = [
                cid
                for cid in cids
                if check_existing_cache_account(store.load_meta(cid), island_id=cid, active_uid=active_uid) == "ok"
            ]
        if coord_mapper is not None and store is not None and coord_mapper.island_id:
            if (
                check_existing_cache_account(
                    store.load_meta(coord_mapper.island_id),
                    island_id=coord_mapper.island_id,
                    active_uid=active_uid,
                )
                != "ok"
            ):
                coord_mapper = None
        if (store is None and coord_mapper is None) or (not cids and coord_mapper is None):
            return None

        try:
            cap = self._capture_player_frame(
                runtime,
                self_name=self_name,
                max_steps=max_steps,
                ensure_map_open=ensure_map_open,
                zoom_max=zoom_max,
                plain_frame=plain_frame,
                anchor_uv=anchor_uv,
                nameplate_box=nameplate_box,
            )
            if cap is None:
                return None

            frame: Frame = cap["frame"]
            eff_hs = float(horizontal_scale_of(runtime))
            eff_vs = float(vertical_scale_of(runtime))
            zoom_reading = self.zoom_reader.read(frame, horizontal_scale=eff_hs, vertical_scale=eff_vs)
            eff_grid_frame = grid_frame
            if eff_grid_frame is None and toggle_load_grid and plain_frame is None:
                eff_grid_frame = self._capture_grid_toggle_pair(runtime, frame)

            prior_gp = (
                prior_cell
                if isinstance(prior_cell, GridPoint)
                else (GridPoint(float(prior_cell[0]), float(prior_cell[1])) if prior_cell is not None else None)
            )

            phase_mapper = coord_mapper
            if phase_mapper is None and store is not None and cids:
                for cand_cid in cids:
                    if store.load_meta(cand_cid) is not None or store.load_grid(cand_cid) is not None:
                        phase_mapper = IslandCoordinateMapper.from_island_cache(store, cand_cid, runtime=runtime)
                        break

            if eff_grid_frame is not None and phase_mapper is not None:
                direct_prior = prior_gp
                if direct_prior is None and predicted_pano_xy is not None:
                    px_p, py_p = float(predicted_pano_xy[0]), float(predicted_pano_xy[1])
                    if math.isfinite(px_p) and math.isfinite(py_p):
                        cu_p, cv_p = phase_mapper.pano_to_cell(px_p, py_p)
                        direct_prior = GridPoint(cu_p, cv_p)
                if direct_prior is not None:
                    hot_pos = self._try_hot_phase_lock(
                        frame=frame,
                        eff_grid_frame=eff_grid_frame,
                        cap=cap,
                        phase_mapper=phase_mapper,
                        direct_prior=direct_prior,
                        eff_hs=eff_hs,
                        eff_vs=eff_vs,
                        zoom_reading=zoom_reading,
                    )
                    if hot_pos is not None:
                        return hot_pos
                has_disk_pano = bool(
                    store is not None
                    and any(
                        (
                            store.load_pano(cand_c) is not None
                            and not is_synthetic_cache_pano(store.load_meta(cand_c))
                        )
                        for cand_c in cids
                    )
                )
                if not has_disk_pano:
                    cold_pos = self._try_cold_phase_lock(
                        runtime,
                        frame=frame,
                        eff_grid_frame=eff_grid_frame,
                        cap=cap,
                        phase_mapper=phase_mapper,
                        eff_hs=eff_hs,
                        eff_vs=eff_vs,
                        zoom_reading=zoom_reading,
                        allow_live_pan=(plain_frame is None),
                    )
                    if cold_pos is not None:
                        return cold_pos

            if store is None:
                return None
            return self._try_register_stitched_atlas(
                runtime=runtime,
                store=store,
                cids=cids,
                coord_mapper=coord_mapper,
                frame=frame,
                eff_grid_frame=eff_grid_frame,
                cap=cap,
                prior_gp=prior_gp,
                predicted_pano_xy=predicted_pano_xy,
                max_prior_radius_cells=max_prior_radius_cells,
                projection=projection,
                eff_hs=eff_hs,
                eff_vs=eff_vs,
                zoom_reading=zoom_reading,
            )
        finally:
            if close_on_finish and plain_frame is None and not getattr(runtime, "stopped", False):
                try:
                    close_map_safe(runtime, prefer_vk_m=True)
                except (TaskStopped, GameWindowClosed):
                    raise
                except Exception:
                    pass


__all__ = [
    "AtlasMeta",
    "AtlasRegistration",
    "ELEVATION_PARALLAX_CELLS_PER_LAYER",
    "PHASE_LOCK_PARALLAX_CELLS_PER_LAYER",
    "GridDiffCalibrator",
    "GridDiffLines",
    "GridPoint",
    "LocalizationError",
    "MapSearchBounds",
    "MapZoomEndpoint",
    "MapZoomReader",
    "MapZoomReading",
    "MaxZoomProjection",
    "PerspectiveGridFit",
    "RegistrationResult",
    "apply_elevation_parallax",
    "elevation_tier_to_parallax_layer",
    "extract_green_grid_perspective_fit",
    "remove_elevation_parallax",
    "resolve_cold_start_phase_lock_without_atlas",
    "resolve_phase_lock_without_atlas",
    "resolve_with_elevation_parallax",
]

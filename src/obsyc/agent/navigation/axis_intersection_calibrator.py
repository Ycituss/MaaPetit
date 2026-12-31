"""两线相交实时位置校准算法（`AxisIntersectionCalibrator`）。

物理流程：
1. 确保打开实时 M 大地图（优先 `map_session.is_map_visible` + `open_map` 兼顾像素与 OCR）；
2. 识别角色（离屏时沿白箭头拉入），用鼠标拖拽将其移至屏幕中心；
3. 点击放大将地图放至最大平面倍率，再次识别并以阻尼微调对准屏幕中心，记录亚像素残差；
4. 依次沿垂直轴与水平轴滑动至相邻地图边（上+左 或 下+右），每步用「去绿线增强模板匹配」累加 2D
   内容位移并持续量测绿色 16×16 区块周期；两轴向量求和自动抵消手滑串轴漂移，再由两正交边界线求交
   反推连续 0.6 m 单格 `(cell_x, cell_y)` 与世界三维坐标 `(x, y, z)`。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Literal

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.task_control import TaskStopped
from .coordinates import IslandCoordinateMapper
from .flat_map import _fit_axis_lattice, _prominent_peaks, estimate_translation
from .game_cache import WorldGrid
from .island_cache import IslandCacheStore
from .map_player_locator import (
    MapPlayerDetection, MapPlayerLocateFrameResult, MapPlayerLocateState,
    SAFE_MAP_RECT, STALL_MAD_THRESHOLD, _pan_map, _safe_map_mad, _zoom_map_to_max,
    locate_map_player, to_normalized_1280x720,
)
from .map_session import close_map_safe, is_map_visible, open_map as open_map_session
from .models import GameWindowClosed, PlayerPosition3D

EdgePair = Literal["auto", "top_left", "bottom_right"]


@dataclass(frozen=True)
class ChunkFrameMeasurement:
    """单帧 M 图中提取的绿色 16×16 区块网格周期与可见网格线像素位置。"""

    chunk_dx_px: float | None
    chunk_dy_px: float | None
    x_lines: tuple[float, ...]
    y_lines: tuple[float, ...]


@dataclass(frozen=True)
class AxisSlideResult:
    """沿单轴向地图边缘滑动后的累积 2D 位移与绿线周期观测。"""

    direction: str
    steps: int
    reached_edge: bool
    sum_dx: float
    sum_dy: float
    last_frame: Frame
    chunk_dx_samples: tuple[float, ...]
    chunk_dy_samples: tuple[float, ...]
    last_measurement: ChunkFrameMeasurement


def _extract_green_grid_mask(bgr: Frame) -> Frame:
    """复用 `flat_map.py` 绿色 16×16 区块线提取公式 `G + 0.45R - 1.45B` 并减去高斯底色。"""
    img = bgr.astype(np.float32)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    green = g + 0.45 * r - 1.45 * b
    blurred = cv2.GaussianBlur(green, (0, 0), 9.0)
    return (((green - blurred) > 10.0) & (g > b + 8.0) & (g > r + 6.0)).astype(np.uint8)


def _detect_axis_period_and_lines(
    profile: Frame, period_min: float, period_max: float,
) -> tuple[float | None, tuple[float, ...]]:
    """优先用 `flat_map._fit_axis_lattice` 拟合周期；单屏仅见 2 条线时退回双峰间距。"""
    fit = _fit_axis_lattice(profile, period_min, period_max)
    if fit is not None:
        indexed, slope, _ = fit
        return (float(slope), tuple(round(indexed[k][0], 2) for k in sorted(indexed)))
    peaks = _prominent_peaks(profile, max(4, int(round(period_min * 0.65))), min_strength=0.10)
    if not peaks:
        return (None, ())
    xs = tuple(round(p[0], 2) for p in peaks)
    if len(peaks) >= 2:
        valid = [peaks[i][0] - peaks[i - 1][0] for i in range(1, len(peaks)) if period_min <= (peaks[i][0] - peaks[i - 1][0]) <= period_max]
        if valid:
            return (float(np.median(valid)), xs)
    return (None, xs)


def measure_chunk_period_from_frame(
    bgr: Frame | None, *, period_min: float | None = None, period_max: float = 750.0,
    horizontal_scale: float = 1.0,
) -> ChunkFrameMeasurement:
    """量测压缩帧内绿色区块网格周期 `(chunk_dx_px, chunk_dy_px)`。

    21:9 下横向周期被压扁为自然周期的 hs 倍，若仍用参考下限会把真实峰全部滤掉；
    因此仅对 X 轴下限按 hs 放宽，Y 轴保持原阈值。返回值仍是压缩帧像素，
    与 `solve_intersection_cell` 的逐轴换算约定一致。
    """
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return ChunkFrameMeasurement(None, None, (), ())
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    hs = min(1.0, max(0.4, float(horizontal_scale)))
    p_min = float(period_min) if period_min is not None else max(64.0, min(220.0, min(h, w) / 6.0))
    mask = _extract_green_grid_mask(bgr)
    # 屏蔽顶部/底部 HUD 条避免误检，保留横向完整列投影与中部安全行投影。
    prof_x = mask[int(round(h * 0.08)) : int(round(h * 0.80)), :].mean(axis=0).astype(np.float32)
    prof_y = mask[:, int(round(w * 0.06)) : int(round(w * 0.96))].mean(axis=1).astype(np.float32)
    dx, x_lines = _detect_axis_period_and_lines(prof_x, p_min * hs, period_max)
    dy, y_lines = _detect_axis_period_and_lines(prof_y, p_min, period_max)
    return ChunkFrameMeasurement(dx, dy, x_lines, y_lines)


def _suppress_green_lines_in_safe_crop(bgr: Frame) -> Frame:
    """裁剪 `SAFE_MAP_RECT` 并用局部平滑替换绿线像素，防止模板匹配被周期绿线锁定在整周期假峰。"""
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    crop = bgr[
        max(0, int(round(h * SAFE_MAP_RECT[1]))) : min(h, int(round(h * SAFE_MAP_RECT[3]))),
        max(0, int(round(w * SAFE_MAP_RECT[0]))) : min(w, int(round(w * SAFE_MAP_RECT[2]))),
    ]
    if crop.size == 0:
        return bgr
    gmask = _extract_green_grid_mask(crop)
    if not np.any(gmask):
        return crop
    dilated = cv2.dilate(gmask, np.ones((3, 3), dtype=np.uint8)) > 0
    out = crop.copy()
    out[dilated] = cv2.GaussianBlur(crop, (0, 0), 3.0)[dilated]
    return out


def estimate_map_translation_no_grid(
    prev: Frame, curr: Frame, *, search_px: int = 260, min_score: float = 0.22,
) -> tuple[float, float, float]:
    """在去除 HUD 与周期绿线干扰后的安全地图区估计内容相对位移 `(dx, dy, score)`。"""
    if prev is None or curr is None or prev.size == 0 or curr.size == 0:
        return (0.0, 0.0, 0.0)
    return estimate_translation(
        _suppress_green_lines_in_safe_crop(prev),
        _suppress_green_lines_in_safe_crop(curr),
        search_px=search_px,
        min_score=min_score,
    )


def _safe_swipe_bounds(frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    x0 = max(24, int(round(frame_w * SAFE_MAP_RECT[0])) + 16)
    y0 = max(24, int(round(frame_h * SAFE_MAP_RECT[1])) + 16)
    x1 = min(frame_w - 24, int(round(frame_w * SAFE_MAP_RECT[2])) - 16)
    y1 = min(frame_h - 24, int(round(frame_h * SAFE_MAP_RECT[3])) - 16)
    return (x0, y0, max(x0 + 40, x1), max(y0 + 40, y1))


def _drag_content(
    runtime: Any, frame_w: int, frame_h: int, content_dx: float, content_dy: float,
    *, duration_ms: int = 280, post_delay: float = 0.20, horizontal_scale: float = 1.0,
) -> bool:
    """按目标地图内容位移 `(content_dx, content_dy)` 在安全区内执行鼠标拖拽（无 `swipe` 时回退平移）。"""
    sx0, sy0, sx1, sy1 = _safe_swipe_bounds(frame_w, frame_h)
    max_x, max_y = max(40.0, (sx1 - sx0) * 0.90), max(40.0, (sy1 - sy0) * 0.90)
    dx = max(-max_x, min(max_x, float(content_dx)))
    dy = max(-max_y, min(max_y, float(content_dy)))
    cx, cy = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
    x1, x2 = int(round(max(sx0, min(sx1, cx - 0.5 * dx)))), int(round(max(sx0, min(sx1, cx + 0.5 * dx))))
    y1, y2 = int(round(max(sy0, min(sy1, cy - 0.5 * dy)))), int(round(max(sy0, min(sy1, cy + 0.5 * dy))))

    if callable(swipe_fn := getattr(runtime, "swipe", None)):
        # Runtime.swipe 与 LiveAgentRuntime.swipe 均以 1280×720 基准坐标入参并在内部按 viewport 映射至实机分辨率；
        # 若原帧为 1920×1080/2560×1440 直接传裸像素会被二次放大出安全区，归一化后 720p 下保持恒等。
        nx1, ny1 = to_normalized_1280x720((float(x1), float(y1)), frame_w, frame_h)
        nx2, ny2 = to_normalized_1280x720((float(x2), float(y2)), frame_w, frame_h)
        swipe_fn(nx1, ny1, nx2, ny2, duration_ms=int(duration_ms), post_delay=float(post_delay))
        return True
    if abs(dx) >= abs(dy) and abs(dx) >= 4.0:
        _pan_map(runtime, "west" if dx > 0.0 else "east", max(60, min(420, int(round(abs(dx) * 0.8)))),
                 horizontal_scale=horizontal_scale)
        return True
    if abs(dy) >= 4.0:
        _pan_map(runtime, "north" if dy > 0.0 else "south", max(60, min(420, int(round(abs(dy) * 0.8)))),
                 horizontal_scale=horizontal_scale)
        return True
    return False


def _slide_vector_for_direction(direction: str, frame_w: int, frame_h: int) -> tuple[float, float]:
    """相机向 `direction` 移动时，屏幕上地图内容应朝相反方向拖拽（north -> 向下拖 dy>0）。

    步长上限按 `SAFE_MAP_RECT` 高度/宽度的 26% 约束，确保单步位移严格小于
    `estimate_translation` 在安全裁剪区内的最大可追踪窗口（约 `0.33 * safe_dim`），防止整步丢失。
    """
    safe_w = float(frame_w) * (SAFE_MAP_RECT[2] - SAFE_MAP_RECT[0])
    safe_h = float(frame_h) * (SAFE_MAP_RECT[3] - SAFE_MAP_RECT[1])
    span_x = min(260.0, max(96.0, safe_w * 0.26))
    span_y = min(108.0, max(56.0, safe_h * 0.26))
    vectors = {"north": (0.0, span_y), "south": (0.0, -span_y), "west": (span_x, 0.0), "east": (-span_x, 0.0)}
    if direction not in vectors:
        raise ValueError(f"不支持的地图边缘滑动方向: {direction}")
    return vectors[direction]


def slide_to_map_edge(
    runtime: Any,
    start_frame: Frame,
    direction: Literal["north", "south", "west", "east"],
    *,
    max_steps: int = 24,
    edge_stop_px: float = 4.0,
    settle_s: float = 0.16,
    period_min: float | None = None,
    horizontal_scale: float = 1.0,
) -> AxisSlideResult:
    """沿单轴持续拖拽 M 地图直至连续 2 步位移停滞，累加精确 2D 内容位移并收集绿线周期。"""
    curr = start_frame
    h, w = int(curr.shape[0]), int(curr.shape[1])
    drag_dx, drag_dy = _slide_vector_for_direction(direction, w, h)
    search_px = int(max(120, min(420, round(max(abs(drag_dx), abs(drag_dy)) * 1.45))))
    is_vertical = direction in ("north", "south")
    expected_sign = 1.0 if direction in ("north", "west") else -1.0

    m0 = measure_chunk_period_from_frame(curr, period_min=period_min, horizontal_scale=horizontal_scale)
    dx_samples = [m0.chunk_dx_px] if m0.chunk_dx_px is not None else []
    dy_samples = [m0.chunk_dy_px] if m0.chunk_dy_px is not None else []
    sum_dx = sum_dy = 0.0
    stall_streak = steps = 0
    reached_edge = False
    last_m = m0

    for _ in range(max(1, int(max_steps))):
        if getattr(runtime, "stopped", False):
            break
        if not _drag_content(
            runtime, w, h, drag_dx, drag_dy, duration_ms=260, post_delay=settle_s,
            horizontal_scale=horizontal_scale,
        ):
            break
        steps += 1
        nxt = runtime.capture()
        if nxt is None or getattr(nxt, "size", 0) == 0:
            break
        mdx, mdy, score = estimate_map_translation_no_grid(curr, nxt, search_px=search_px)
        mad = _safe_map_mad(curr, nxt)
        axis_delta = mdy if is_vertical else mdx
        moved = score >= 0.22 and abs(axis_delta) >= float(edge_stop_px) and (axis_delta * expected_sign) > 0.0
        if score >= 0.22 and (abs(mdx) >= 1.0 or abs(mdy) >= 1.0) and (axis_delta * expected_sign) >= -2.0:
            sum_dx += mdx
            sum_dy += mdy
        curr = nxt
        last_m = measure_chunk_period_from_frame(curr, period_min=period_min, horizontal_scale=horizontal_scale)
        if last_m.chunk_dx_px is not None:
            dx_samples.append(last_m.chunk_dx_px)
        if last_m.chunk_dy_px is not None:
            dy_samples.append(last_m.chunk_dy_px)
        if (not moved) or mad < STALL_MAD_THRESHOLD:
            stall_streak += 1
            if stall_streak >= 2:
                reached_edge = True
                break
        else:
            stall_streak = 0

    return AxisSlideResult(
        direction=direction, steps=steps, reached_edge=reached_edge,
        sum_dx=round(sum_dx, 3), sum_dy=round(sum_dy, 3), last_frame=curr,
        chunk_dx_samples=tuple(dx_samples), chunk_dy_samples=tuple(dy_samples), last_measurement=last_m,
    )


def _refine_corner_edge_margin_chunks(
    base_margin_chunks: float, lines: tuple[float, ...],
    *, center_px: float, border_px: float, chunk_px: float, is_hi_edge: bool,
) -> tuple[float, float | None]:
    """当角点帧在视口边沿附近检出外边绿线时微调边界余量；距离超 0.35 周期时放弃以防整块偏移。"""
    if not lines or chunk_px <= 1e-3:
        return (base_margin_chunks, None)
    nearest = min(lines, key=lambda v: abs(v - border_px))
    if abs(nearest - border_px) > 0.35 * chunk_px:
        return (base_margin_chunks, None)
    margin_px = (nearest - center_px) if is_hi_edge else (center_px - nearest)
    return (margin_px / chunk_px, float(nearest))


def solve_intersection_cell(
    *, total_dx: float, total_dy: float, res_x_px: float, res_y_px: float,
    chunk_dx_px: float, chunk_dy_px: float, frame_size: tuple[int, int],
    world_grid: WorldGrid, edge_pair: Literal["top_left", "bottom_right"],
    chunk_size: int = 16, corner_measurement: ChunkFrameMeasurement | None = None,
    edge_margins: tuple[float, float] | None = None,
) -> tuple[float, float, dict[str, Any]]:
    """由两正交边缘滑动总位移、中心残差与绿线区块周期求交，反推连续 0.6 m 格 `(cell_x, cell_y)`。

    两段 2D 内容位移向量求和 `total_dx = dx1 + dx2` 在代数上精确抵消手滑串轴漂移，
    再结合角点视口中心位置 `cam_corner` 与初始残差 `res` 即得 `cell = cam_corner + (total + res) / cell_px`。
    """
    fw, fh = int(frame_size[0]), int(frame_size[1])
    cx, cy = fw * 0.5, fh * 0.5
    cdx, cdy = max(1e-3, float(chunk_dx_px)), max(1e-3, float(chunk_dy_px))
    csize = max(1, int(chunk_size))
    cell_dx_px, cell_dy_px = cdx / float(csize), cdy / float(csize)
    is_br = edge_pair == "bottom_right"

    if edge_margins is not None:
        edge_offset_x_chunks, edge_offset_y_chunks = float(edge_margins[0]), float(edge_margins[1])
        x_border_line = y_border_line = None
    else:
        x_lines = corner_measurement.x_lines if corner_measurement is not None else ()
        y_lines = corner_measurement.y_lines if corner_measurement is not None else ()
        edge_offset_x_chunks, x_border_line = _refine_corner_edge_margin_chunks(
            ((fw - cx) if is_br else cx) / cdx, x_lines,
            center_px=cx, border_px=(float(fw) if is_br else 0.0), chunk_px=cdx, is_hi_edge=is_br,
        )
        edge_offset_y_chunks, y_border_line = _refine_corner_edge_margin_chunks(
            ((fh - cy) if is_br else cy) / cdy, y_lines,
            center_px=cy, border_px=(float(fh) if is_br else 0.0), chunk_px=cdy, is_hi_edge=is_br,
        )

    cam_corner_x = (float(world_grid.width) - edge_offset_x_chunks * csize) if is_br else (edge_offset_x_chunks * csize)
    cam_corner_y = (float(world_grid.height) - edge_offset_y_chunks * csize) if is_br else (edge_offset_y_chunks * csize)
    shift_x_px, shift_y_px = float(total_dx) + float(res_x_px), float(total_dy) + float(res_y_px)
    cells_x, cells_y = shift_x_px / cell_dx_px, shift_y_px / cell_dy_px
    cell_x, cell_y = cam_corner_x + cells_x, cam_corner_y + cells_y

    diag: dict[str, Any] = {
        "edge_pair": edge_pair,
        "chunk_dx_px": round(cdx, 3), "chunk_dy_px": round(cdy, 3),
        "cell_dx_px": round(cell_dx_px, 4), "cell_dy_px": round(cell_dy_px, 4),
        "total_dx_px": round(float(total_dx), 3), "total_dy_px": round(float(total_dy), 3),
        "residual_px": [round(float(res_x_px), 2), round(float(res_y_px), 2)],
        "chunks_traveled": [round(shift_x_px / cdx, 4), round(shift_y_px / cdy, 4)],
        "cells_traveled": [round(cells_x, 3), round(cells_y, 3)],
        "edge_offset_chunks": [round(edge_offset_x_chunks, 4), round(edge_offset_y_chunks, 4)],
        "corner_cam_cell": [round(cam_corner_x, 3), round(cam_corner_y, 3)],
        "corner_border_lines_px": [x_border_line, y_border_line],
        "solved_cell_xy": [round(cell_x, 3), round(cell_y, 3)],
    }
    return (cell_x, cell_y, diag)


class AxisIntersectionCalibrator:
    """两线相交校准器：居中角色 → 放至最大复检对准 → 双正交边滑动测距求交 → 输出 `(x, y, z)`。"""

    mode: str = "axis_intersection"

    def __init__(
        self, *, coarse_center_tol_px: float = 42.0, fine_center_tol_px: float = 18.0,
        max_offscreen_steps: int = 12, max_coarse_steps: int = 4, max_fine_steps: int = 3,
        max_edge_steps: int = 24, edge_stop_px: float = 4.0, zoom_clicks: int = 8, settle_s: float = 0.16,
    ) -> None:
        self.coarse_center_tol_px = float(coarse_center_tol_px)
        self.fine_center_tol_px = float(fine_center_tol_px)
        self.max_offscreen_steps = max(1, int(max_offscreen_steps))
        self.max_coarse_steps = max(1, int(max_coarse_steps))
        self.max_fine_steps = max(1, int(max_fine_steps))
        self.max_edge_steps = max(2, int(max_edge_steps))
        self.edge_stop_px = float(edge_stop_px)
        self.zoom_clicks = max(1, int(zoom_clicks))
        self.settle_s = float(settle_s)

    def _detect_player(
        self, frame: Frame, *, target_name: str | None = None, horizontal_scale: float = 1.0,
    ) -> tuple[MapPlayerLocateFrameResult, MapPlayerDetection | None]:
        res = locate_map_player(
            frame, target_name=target_name, enable_global_fallback=True,
            horizontal_scale=horizontal_scale,
        )
        return (res, res.primary)

    def _center_player_with_mouse(
        self, runtime: Any, frame: Frame, *, target_name: str | None,
        tol_px: float, max_steps: int, allow_offscreen: bool, damping: float = 1.0,
        horizontal_scale: float = 1.0,
    ) -> tuple[Frame, MapPlayerDetection | None, tuple[float, float], int]:
        """用鼠标拖拽将识别到的角色对准屏幕中心，返回 `(best_frame, best_det, (res_x, res_y), drags)`。"""
        curr = frame
        drags = 0
        h, w = int(curr.shape[0]), int(curr.shape[1])

        if allow_offscreen:
            for _ in range(self.max_offscreen_steps):
                if getattr(runtime, "stopped", False):
                    break
                res, det = self._detect_player(
                    curr, target_name=target_name, horizontal_scale=horizontal_scale,
                )
                if res.state == MapPlayerLocateState.IN_VIEW and det is not None:
                    break
                if res.state == MapPlayerLocateState.OFF_SCREEN and det is not None and det.white_arrow is not None:
                    vx, vy = det.white_arrow.direction_vec
                    scale = max(abs(vx), abs(vy), 1e-6)
                    _drag_content(
                        runtime, w, h, -(vx / scale) * 320.0, -(vy / scale) * 200.0,
                        post_delay=self.settle_s, horizontal_scale=horizontal_scale,
                    )
                    drags += 1
                    nxt = runtime.capture()
                    if nxt is not None and getattr(nxt, "size", 0) > 0:
                        curr = nxt
                    continue
                break

        gain = float(damping)
        best_err = float("inf")
        best_frame = curr
        best_det: MapPlayerDetection | None = None
        best_res = (0.0, 0.0)
        prev_err_vec: tuple[float, float] | None = None

        for _ in range(max_steps + 1):
            if getattr(runtime, "stopped", False):
                break
            res, det = self._detect_player(
                curr, target_name=target_name, horizontal_scale=horizontal_scale,
            )
            if res.state != MapPlayerLocateState.IN_VIEW or det is None:
                break
            h, w = int(curr.shape[0]), int(curr.shape[1])
            cx, cy = float(w) * 0.5, float(h) * 0.5
            fx, fy = det.effective_foot_pos
            ex, ey = float(fx) - cx, float(fy) - cy
            err = math.hypot(ex, ey)
            if err < best_err:
                best_err, best_frame, best_det, best_res = err, curr, det, (ex, ey)
            if err <= tol_px or drags >= max_steps + (self.max_offscreen_steps if allow_offscreen else 0):
                break
            # 反震荡阻尼：若误差向量相对上一步反向（过冲），立即折半增益防止来回拉扯。
            if prev_err_vec is not None and (ex * prev_err_vec[0] + ey * prev_err_vec[1]) < 0.0:
                gain = max(0.35, gain * 0.55)
            prev_err_vec = (ex, ey)
            cmd_dx, cmd_dy = -ex * gain, -ey * gain
            if not _drag_content(
                runtime, w, h, cmd_dx, cmd_dy, post_delay=self.settle_s,
                horizontal_scale=horizontal_scale,
            ):
                break
            drags += 1
            nxt = runtime.capture()
            if nxt is None or getattr(nxt, "size", 0) == 0:
                break
            mdx, mdy, score = estimate_map_translation_no_grid(
                curr, nxt, search_px=max(80, int(round(max(abs(cmd_dx), abs(cmd_dy)) * 1.8))),
            )
            cmd_norm, act_norm = math.hypot(cmd_dx, cmd_dy), math.hypot(mdx, mdy)
            if score >= 0.25 and cmd_norm >= 16.0 and act_norm >= 4.0 and 0.25 <= (act_norm / cmd_norm) <= 2.5:
                gain = max(0.35, min(1.35, gain / (act_norm / cmd_norm)))
            curr = nxt

        return (best_frame, best_det, best_res, drags)

    def _choose_edge_pair(
        self, edge_pair: str, world_grid: WorldGrid, mapper: IslandCoordinateMapper,
        predicted_pano_xy: tuple[float, float] | None,
    ) -> Literal["top_left", "bottom_right"]:
        norm = str(edge_pair or "auto").strip().lower()
        if norm in ("top_left", "bottom_right"):
            return "bottom_right" if norm == "bottom_right" else "top_left"
        if predicted_pano_xy is not None:
            cx, cy = mapper.pano_to_cell(predicted_pano_xy[0], predicted_pano_xy[1])
            if cx > world_grid.width * 0.5 and cy > world_grid.height * 0.5:
                return "bottom_right"
        return "top_left"

    def calibrate(
        self, runtime: Any, *, cache_root: Path | str | None = None, island_id: str = "",
        ensure_map_open: bool = True, close_on_finish: bool = True,
        coord_mapper: IslandCoordinateMapper | None = None, target_name: str | None = None,
        edge_pair: str = "auto", edge_margins: tuple[float, float] | None = None,
        predicted_pano_xy: tuple[float, float] | None = None,
        default_chunk_px: float | None = None, period_min: float | None = None, **kwargs: Any,
    ) -> PlayerPosition3D | None:
        """执行完整两线相交实时位置校准并返回 `PlayerPosition3D(x, y, z)`。"""
        del kwargs
        t0 = time.monotonic()
        mapper = coord_mapper
        if mapper is None and cache_root is not None and island_id:
            mapper = IslandCoordinateMapper.from_island_cache(IslandCacheStore(Path(cache_root)), island_id, runtime=runtime)
        if mapper is None:
            mapper = IslandCoordinateMapper(island_id=island_id, planet_name=island_id)
        world_grid = mapper.world_grid

        hs = horizontal_scale_of(runtime)
        opened_here = False
        if ensure_map_open:
            frame0 = runtime.capture()
            if not is_map_visible(runtime, frame0):
                if not open_map_session(runtime, is_map_open_fn=is_map_visible):
                    return None
                opened_here = True

        try:
            frame_open = runtime.capture()
            if frame_open is None or getattr(frame_open, "size", 0) == 0:
                return None

            _, coarse_det, _, coarse_drags = self._center_player_with_mouse(
                runtime, frame_open, target_name=target_name, tol_px=self.coarse_center_tol_px,
                max_steps=self.max_coarse_steps, allow_offscreen=True, damping=1.0,
                horizontal_scale=hs,
            )
            if coarse_det is None:
                return None

            zoomed_frame = _zoom_map_to_max(runtime, clicks=self.zoom_clicks)
            if zoomed_frame is None or getattr(zoomed_frame, "size", 0) == 0:
                zoomed_frame = runtime.capture()
            if zoomed_frame is None or getattr(zoomed_frame, "size", 0) == 0:
                return None

            aligned_frame, aligned_det, (res_x_px, res_y_px), fine_drags = self._center_player_with_mouse(
                runtime, zoomed_frame, target_name=target_name, tol_px=self.fine_center_tol_px,
                max_steps=self.max_fine_steps, allow_offscreen=False, damping=0.85,
                horizontal_scale=hs,
            )
            if aligned_det is None:
                aligned_det, res_x_px, res_y_px = coarse_det, 0.0, 0.0

            yaw_deg = float(aligned_det.orange_arrow.compass_heading_deg) if aligned_det.orange_arrow is not None else None
            chosen_pair = self._choose_edge_pair(edge_pair, world_grid, mapper, predicted_pano_xy)
            v_dir: Literal["north", "south"] = "south" if chosen_pair == "bottom_right" else "north"
            h_dir: Literal["west", "east"] = "east" if chosen_pair == "bottom_right" else "west"

            start_m = measure_chunk_period_from_frame(aligned_frame, period_min=period_min, horizontal_scale=hs)
            v_slide = slide_to_map_edge(
                runtime, aligned_frame, v_dir, max_steps=self.max_edge_steps,
                edge_stop_px=self.edge_stop_px, settle_s=self.settle_s, period_min=period_min,
                horizontal_scale=hs,
            )
            if not v_slide.reached_edge:
                if callable(log_fn := getattr(runtime, "log", None)):
                    log_fn(
                        f"[axis_intersection] 垂直轴({v_dir})未确认到达地图边界"
                        f"（步数={v_slide.steps}/{self.max_edge_steps}），放弃求交交由上层回退。",
                        detail=True,
                    )
                return None

            h_slide = slide_to_map_edge(
                runtime, v_slide.last_frame, h_dir, max_steps=self.max_edge_steps,
                edge_stop_px=self.edge_stop_px, settle_s=self.settle_s, period_min=period_min,
                horizontal_scale=hs,
            )
            if not h_slide.reached_edge:
                if callable(log_fn := getattr(runtime, "log", None)):
                    log_fn(
                        f"[axis_intersection] 水平轴({h_dir})未确认到达地图边界"
                        f"（步数={h_slide.steps}/{self.max_edge_steps}），放弃求交交由上层回退。",
                        detail=True,
                    )
                return None

            all_dx = list(v_slide.chunk_dx_samples) + list(h_slide.chunk_dx_samples) + ([start_m.chunk_dx_px] if start_m.chunk_dx_px is not None else [])
            all_dy = list(v_slide.chunk_dy_samples) + list(h_slide.chunk_dy_samples) + ([start_m.chunk_dy_px] if start_m.chunk_dy_px is not None else [])
            fallback_chunk = float(default_chunk_px) if default_chunk_px is not None else float(mapper.cell_px * mapper.chunk_size)
            chunk_dx_px = float(np.median(all_dx)) if all_dx else (float(np.median(all_dy)) if all_dy else fallback_chunk)
            chunk_dy_px = float(np.median(all_dy)) if all_dy else chunk_dx_px

            fh, fw = int(aligned_frame.shape[0]), int(aligned_frame.shape[1])
            cell_x, cell_y, solve_diag = solve_intersection_cell(
                total_dx=v_slide.sum_dx + h_slide.sum_dx, total_dy=v_slide.sum_dy + h_slide.sum_dy,
                res_x_px=res_x_px, res_y_px=res_y_px, chunk_dx_px=chunk_dx_px, chunk_dy_px=chunk_dy_px,
                frame_size=(fw, fh), world_grid=world_grid, edge_pair=chosen_pair,
                chunk_size=mapper.chunk_size, corner_measurement=h_slide.last_measurement, edge_margins=edge_margins,
            )

            conf = max(0.15, min(0.99, float(aligned_det.confidence) * (0.95 if (all_dx or all_dy) else 0.80)))
            diag_meta: dict[str, Any] = {
                "swipes_used": coarse_drags + fine_drags + v_slide.steps + h_slide.steps,
                "elapsed_seconds": round(time.monotonic() - t0, 2),
                "axis_intersection": {
                    **solve_diag,
                    "vertical_dir": v_dir, "horizontal_dir": h_dir,
                    "vertical_steps": v_slide.steps, "horizontal_steps": h_slide.steps,
                    "vertical_reached_edge": v_slide.reached_edge, "horizontal_reached_edge": h_slide.reached_edge,
                    "vertical_delta_px": [v_slide.sum_dx, v_slide.sum_dy],
                    "horizontal_delta_px": [h_slide.sum_dx, h_slide.sum_dy],
                    "coarse_drags": coarse_drags, "fine_drags": fine_drags,
                    "grid_samples_x": len(all_dx), "grid_samples_y": len(all_dy),
                    "opened_map_here": opened_here,
                },
            }
            return mapper.cell_to_position3d(
                cell_x, cell_y, yaw_deg=yaw_deg, yaw_known=(yaw_deg is not None),
                calibration_mode=self.mode, source="axis_intersection",
                confidence=conf, timestamp=time.time(), meta=diag_meta,
            )
        finally:
            if close_on_finish and not getattr(runtime, "stopped", False):
                try:
                    close_map_safe(runtime, prefer_vk_m=True)
                except (TaskStopped, GameWindowClosed):
                    raise
                except Exception:
                    pass


__all__ = [
    "AxisIntersectionCalibrator", "AxisSlideResult", "ChunkFrameMeasurement", "EdgePair",
    "estimate_map_translation_no_grid", "measure_chunk_period_from_frame",
    "slide_to_map_edge", "solve_intersection_cell",
]

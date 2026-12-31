"""M 地图共享视觉测量组件：缩放滑块读取与归一化 ROI 像素换算。

作为底层叶节点供 `map_player_locator` 与 `grid_diff_localizer` 单向依赖，
彻底消除二者之间的双向循环导入。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math

import cv2
import numpy as np

from obsyc.agent.img_types import Frame

Uv = tuple[float, float]
UvRect = tuple[float, float, float, float]  # (left, top, right, bottom) in [0, 1]


def _try_pixel_rect(width: int, height: int, roi: UvRect) -> tuple[int, int, int, int] | None:
    """将归一化 `[left, top, right, bottom]` ROI 转换为合法整型像素矩形 `(x, y, w, h)`。"""
    if width <= 0 or height <= 0:
        return None
    left_n, top_n, right_n, bottom_n = roi
    if not all(math.isfinite(v) for v in (left_n, top_n, right_n, bottom_n)):
        return None
    if left_n >= right_n or top_n >= bottom_n:
        return None
    x0 = int(math.floor(max(0.0, min(1.0, left_n)) * width))
    y0 = int(math.floor(max(0.0, min(1.0, top_n)) * height))
    x1 = int(math.ceil(max(0.0, min(1.0, right_n)) * width))
    y1 = int(math.ceil(max(0.0, min(1.0, bottom_n)) * height))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


class MapZoomEndpoint(StrEnum):
    """M 地图左侧缩放滑块端点分类。"""

    UNKNOWN = "unknown"
    MIN = "min"
    MID = "mid"
    MAX = "max"


@dataclass(frozen=True, slots=True)
class MapZoomReading:
    """单帧 M 地图缩放滑块读数。"""

    fraction: float | None
    endpoint: MapZoomEndpoint
    bottom_bar_detected: bool


class MapZoomReader:
    """从 M 地图左侧滑块 ROI 读取黄色滑块平顶边并映射到 `[0, 1]`（0=Min, 1=Max）。"""

    SLIDER_ROI: UvRect = (0.020, 0.335, 0.055, 0.585)
    MAP_BOTTOM_BAR_ROI: UvRect = (0.060, 0.706, 0.346, 0.769)
    MAP_CENTER_SCROLL_POINT: Uv = (0.500, 0.500)
    LOAD_GRID_TOGGLE_POINT: Uv = (0.892, 0.056)

    MIN_ZOOM_MAX_FRACTION: float = 0.05
    MAX_ZOOM_MIN_FRACTION: float = 0.95
    TRACK_TOP_NORM_Y: float = 0.3514
    TRACK_BOTTOM_NORM_Y: float = 0.5202
    BOTTOM_BAR_TEMPLATE_THRESHOLD: float = 0.75

    def __init__(self, bottom_bar_template: Frame | None = None) -> None:
        self._bottom_bar_template = bottom_bar_template

    @staticmethod
    def _scale_left_hud_roi(
        roi: UvRect,
        *,
        horizontal_scale: float = 1.0,
        vertical_scale: float = 1.0,
        bottom_anchored: bool = False,
    ) -> UvRect:
        """按 21:9 边缘贴边横向压缩与 16:10 纵向 MatchWidth 缩放映射归一化左侧 HUD ROI。"""
        hs = min(1.0, max(0.4, float(horizontal_scale)))
        vs = min(1.0, max(0.4, float(vertical_scale)))
        left_n, top_n, right_n, bottom_n = roi
        if hs < 0.999:
            left_n = max(0.0, left_n * hs)
            right_n = min(1.0, right_n * hs)
        if vs < 0.999:
            if bottom_anchored:
                top_n = max(0.0, 1.0 - (1.0 - top_n) * vs)
                bottom_n = min(1.0, 1.0 - (1.0 - bottom_n) * vs)
            else:
                top_n = max(0.0, 0.5 + (top_n - 0.5) * vs)
                bottom_n = min(1.0, 0.5 + (bottom_n - 0.5) * vs)
        return (left_n, top_n, right_n, bottom_n)

    @classmethod
    def estimate_zoom_fraction(
        cls,
        frame_bgr: Frame | None,
        *,
        horizontal_scale: float = 1.0,
        vertical_scale: float = 1.0,
    ) -> float | None:
        """读取左侧黄色滑块平顶边并线性映射至 `[0.0, 1.0]`；未检测到滑块返回 `None`。"""
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.size == 0:
            return None
        hs = min(1.0, max(0.4, float(horizontal_scale)))
        vs = min(1.0, max(0.4, float(vertical_scale)))
        fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        scaled_roi = cls._scale_left_hud_roi(
            cls.SLIDER_ROI, horizontal_scale=hs, vertical_scale=vs, bottom_anchored=False,
        )
        rect = _try_pixel_rect(fw, fh, scaled_roi)
        if rect is None:
            return None
        rx, ry, rw, rh = rect
        sub = frame_bgr[ry : ry + rh, rx : rx + rw]
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([15, 90, 75], dtype=np.uint8), np.array([34, 255, 255], dtype=np.uint8))

        min_flat_run = max(3, int(round(fw * 0.012 * hs)))
        top_row = -1
        sub_i16 = sub.astype(np.int16)
        row_yellow_counts = np.count_nonzero(mask, axis=1)

        for r in range(rh):
            if int(row_yellow_counts[r]) < min_flat_run:
                continue
            row_px = sub_i16[r]
            row_mask = mask[r]
            run_start = 0
            for c in range(1, rw + 1):
                if c < rw:
                    diff0 = abs(int(row_px[c, 0]) - int(row_px[run_start, 0]))
                    diff1 = abs(int(row_px[c, 1]) - int(row_px[run_start, 1]))
                    diff2 = abs(int(row_px[c, 2]) - int(row_px[run_start, 2]))
                    if diff0 <= 2 and diff1 <= 2 and diff2 <= 2:
                        continue
                # 要求平滑黄段位于 ROI 内部（run_start > 0 且 c < rw），排除贴边非滑块伪影。
                if run_start > 0 and c < rw and (c - run_start) >= min_flat_run and row_mask[run_start] != 0:
                    if int(np.count_nonzero(row_mask[run_start:c])) >= min_flat_run:
                        top_row = r
                        break
                run_start = c
            if top_row >= 0:
                break

        if top_row < 0:
            return None
        ny = (ry + top_row) / float(fh)
        track_top = 0.5 + (cls.TRACK_TOP_NORM_Y - 0.5) * vs if vs < 0.999 else cls.TRACK_TOP_NORM_Y
        track_bot = 0.5 + (cls.TRACK_BOTTOM_NORM_Y - 0.5) * vs if vs < 0.999 else cls.TRACK_BOTTOM_NORM_Y
        frac = (track_bot - ny) / max(1e-6, track_bot - track_top)
        return max(0.0, min(1.0, float(frac)))

    @classmethod
    def classify(cls, fraction: float | None) -> MapZoomEndpoint:
        if fraction is None or not math.isfinite(fraction):
            return MapZoomEndpoint.UNKNOWN
        if fraction <= cls.MIN_ZOOM_MAX_FRACTION:
            return MapZoomEndpoint.MIN
        if fraction >= cls.MAX_ZOOM_MIN_FRACTION:
            return MapZoomEndpoint.MAX
        return MapZoomEndpoint.MID

    @classmethod
    def is_two_frame_min_confirmed(cls, f1: float | None, f2: float | None) -> bool:
        return (
            f1 is not None
            and f2 is not None
            and math.isfinite(f1)
            and math.isfinite(f2)
            and f1 <= cls.MIN_ZOOM_MAX_FRACTION
            and f2 <= cls.MIN_ZOOM_MAX_FRACTION
        )

    @classmethod
    def is_two_frame_max_confirmed(cls, f1: float | None, f2: float | None) -> bool:
        return (
            f1 is not None
            and f2 is not None
            and math.isfinite(f1)
            and math.isfinite(f2)
            and f1 >= cls.MAX_ZOOM_MIN_FRACTION
            and f2 >= cls.MAX_ZOOM_MIN_FRACTION
        )

    def _detect_bottom_bar(
        self,
        frame_bgr: Frame | None,
        has_slider: bool,
        *,
        horizontal_scale: float = 1.0,
        vertical_scale: float = 1.0,
    ) -> bool:
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.size == 0:
            return False
        fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        scaled_roi = self._scale_left_hud_roi(
            self.MAP_BOTTOM_BAR_ROI,
            horizontal_scale=horizontal_scale,
            vertical_scale=vertical_scale,
            bottom_anchored=True,
        )
        rect = _try_pixel_rect(fw, fh, scaled_roi)
        if rect is None:
            return False
        rx, ry, rw, rh = rect
        sub = frame_bgr[ry : ry + rh, rx : rx + rw]
        if self._bottom_bar_template is not None and self._bottom_bar_template.size > 0:
            tpl = cv2.resize(self._bottom_bar_template, (rw, rh), interpolation=cv2.INTER_AREA)
            score = float(cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
            return math.isfinite(score) and score >= self.BOTTOM_BAR_TEMPLATE_THRESHOLD
        if not has_slider:
            return False
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        light = cv2.inRange(hsv, np.array([0, 0, 140], dtype=np.uint8), np.array([180, 95, 255], dtype=np.uint8))
        return float(np.count_nonzero(light)) / float(max(1, rw * rh)) >= 0.035

    def read(
        self,
        frame_bgr: Frame | None,
        *,
        horizontal_scale: float = 1.0,
        vertical_scale: float = 1.0,
    ) -> MapZoomReading:
        fraction = self.estimate_zoom_fraction(
            frame_bgr,
            horizontal_scale=horizontal_scale,
            vertical_scale=vertical_scale,
        )
        bottom_bar = self._detect_bottom_bar(
            frame_bgr,
            fraction is not None,
            horizontal_scale=horizontal_scale,
            vertical_scale=vertical_scale,
        )
        return MapZoomReading(
            fraction=fraction,
            endpoint=self.classify(fraction),
            bottom_bar_detected=bottom_bar,
        )


__all__ = [
    "MapZoomEndpoint",
    "MapZoomReader",
    "MapZoomReading",
    "Uv",
    "UvRect",
    "_try_pixel_rect",
]

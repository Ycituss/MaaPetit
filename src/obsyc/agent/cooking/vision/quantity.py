"""The batch bar left of ``开始烹饪``: its ``+`` button and the knob of its slider.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.game_view import desquash_frame, hud_x
from obsyc.agent.img_types import Frame

from obsyc.agent.cooking.vision.buttons import CookButtons, CookStartButton

# Quantity `+` circular button anchored immediately left of `开始烹饪` (1280x720 normalized).
# Active state renders a bright cream-white circle (~35x35 in 16:9, ~35x32 in 16:10) with a
# dark `+` cross at its center; disabled/MAX state drops the circle to dark grey (V~61).
QUANTITY_PLUS_HUD_X = 986
QUANTITY_PLUS_ROI_HALF_W = 30
QUANTITY_PLUS_ROI_HALF_H = 26
QUANTITY_PLUS_EXPECTED_DY = 1
QUANTITY_PLUS_WHITE_MAX_SAT = 70
QUANTITY_PLUS_WHITE_MIN_VAL = 180
QUANTITY_PLUS_MIN_W = 22
QUANTITY_PLUS_MAX_W = 46
QUANTITY_PLUS_MIN_H = 20
QUANTITY_PLUS_MAX_H = 46
QUANTITY_PLUS_MIN_AREA = 240
QUANTITY_PLUS_MIN_FILL = 0.40
QUANTITY_PLUS_MAX_FILL = 0.85
QUANTITY_PLUS_PATCH_RADIUS = 12
QUANTITY_PLUS_DIAG_MIN_VAL = 180.0
QUANTITY_PLUS_CROSS_MAX_VAL = 175.0
QUANTITY_PLUS_CONTRAST_MIN = 45.0

# Quantity slider orange circular knob anchored left of the `+` button (1280x720 normalized).
# Vertical ROI half-height (+/-19 px) strictly stays inside the dark slider capsule below the
# floating quantity number bubble (~30 px above the knob), while a 23 px vertical morphological
# opening removes orange track fill bars (~19 px in 16:10, up to ~21 px in 16:9) when
# quantity > 1 so the circular knob core stays isolated at its exact center.
QUANTITY_SLIDER_ROI_LEFT_OFFSET = 225
QUANTITY_SLIDER_ROI_RIGHT_OFFSET = 24
QUANTITY_SLIDER_ROI_HALF_H = 19
QUANTITY_SLIDER_END_OFFSET = 32
QUANTITY_SLIDER_ORANGE_H_MIN = 12
QUANTITY_SLIDER_ORANGE_H_MAX = 34
QUANTITY_SLIDER_ORANGE_S_MIN = 100
QUANTITY_SLIDER_ORANGE_V_MIN = 170
QUANTITY_SLIDER_OPEN_H = 23
QUANTITY_SLIDER_MIN_W = 12
QUANTITY_SLIDER_MAX_W = 44
QUANTITY_SLIDER_MIN_H = 23
QUANTITY_SLIDER_MAX_H = 38
QUANTITY_SLIDER_MIN_AREA = 220
QUANTITY_SLIDER_MIN_FILL = 0.55
QUANTITY_SLIDER_MAX_DY = 6

_SLIDER_OPEN_KERNEL = np.ones((QUANTITY_SLIDER_OPEN_H, 1), dtype=np.uint8)

_PLUS_GRID_Y, _PLUS_GRID_X = np.ogrid[
    -QUANTITY_PLUS_PATCH_RADIUS : QUANTITY_PLUS_PATCH_RADIUS + 1,
    -QUANTITY_PLUS_PATCH_RADIUS : QUANTITY_PLUS_PATCH_RADIUS + 1,
]
_PLUS_DIST = np.hypot(_PLUS_GRID_X, _PLUS_GRID_Y)
_PLUS_CROSS_MASK = (
    ((np.abs(_PLUS_GRID_X) <= 2) & (np.abs(_PLUS_GRID_Y) <= 6))
    | ((np.abs(_PLUS_GRID_Y) <= 2) & (np.abs(_PLUS_GRID_X) <= 6))
)
_PLUS_DIAG_MASK = (
    (_PLUS_DIST >= 6.0)
    & (_PLUS_DIST <= 11.0)
    & (np.abs(_PLUS_GRID_X) >= 4)
    & (np.abs(_PLUS_GRID_Y) >= 4)
)


@dataclass(frozen=True)
class QuantityPlusButton:
    click_point: tuple[int, int]
    box: tuple[int, int, int, int]
    contrast: float


@dataclass(frozen=True)
class QuantitySliderKnob:
    center: tuple[int, int]
    box: tuple[int, int, int, int]
    drag_end: tuple[int, int]


class QuantityBar(CookButtons):
    """Found from ``开始烹饪``, whose row it stands in; greyed out, neither part is reported."""

    @video_annotations.show_plus
    def detect_quantity_plus_button(
        self,
        frame: Frame,
        cook_btn: CookStartButton | None = None,
    ) -> QuantityPlusButton | None:
        """Detect the active (clickable) white circular `+` button left of `开始烹饪`.

        Returns `None` when the button is dimmed/disabled (already at 5x MAX or max craftable),
        obscured, or absent. Use the HUD for x and the detected Cook row for y.
        """
        if frame.ndim != 3:
            return None
        btn = cook_btn if cook_btn is not None else self.detect_cook_button(frame)
        if btn is None or not btn.enabled:
            return None

        frame_h, frame_w = frame.shape[:2]
        h_scale = self.horizontal_scale()
        # Localized templates crop different amounts of the Cook button.
        expected_cx = hud_x(QUANTITY_PLUS_HUD_X, h_scale)
        bcy = btn.click_point[1]
        roi_half_w = (
            QUANTITY_PLUS_ROI_HALF_W
            if h_scale >= 0.999
            else max(1, int(np.ceil(QUANTITY_PLUS_ROI_HALF_W * h_scale)))
        )
        x0 = max(0, expected_cx - roi_half_w)
        x1 = min(frame_w, expected_cx + roi_half_w)
        y0 = max(0, bcy - QUANTITY_PLUS_ROI_HALF_H)
        y1 = min(frame_h, bcy + QUANTITY_PLUS_ROI_HALF_H)
        if x1 <= x0 or y1 <= y0:
            return None

        raw_w = x1 - x0
        roi_bgr = desquash_frame(frame[y0:y1, x0:x1], h_scale)
        roi_h, roi_w = roi_bgr.shape[:2]
        if roi_w < QUANTITY_PLUS_MIN_W or roi_h < QUANTITY_PLUS_MIN_H:
            return None

        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        white = (
            (roi_hsv[:, :, 1] <= QUANTITY_PLUS_WHITE_MAX_SAT)
            & (roi_hsv[:, :, 2] >= QUANTITY_PLUS_WHITE_MIN_VAL)
        )
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(white.astype(np.uint8))
        if num_labels <= 1:
            return None

        rad = QUANTITY_PLUS_PATCH_RADIUS
        x_ratio = raw_w / float(roi_w)
        expected_local_cx = (expected_cx - x0 + 0.5) / x_ratio - 0.5
        expected_cy = float(bcy + QUANTITY_PLUS_EXPECTED_DY)
        best: tuple[float, float, QuantityPlusButton] | None = None

        for label_idx in range(1, num_labels):
            lx = int(stats[label_idx, cv2.CC_STAT_LEFT])
            ly = int(stats[label_idx, cv2.CC_STAT_TOP])
            ww = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            hh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if (
                area < QUANTITY_PLUS_MIN_AREA
                or not (QUANTITY_PLUS_MIN_W <= ww <= QUANTITY_PLUS_MAX_W)
                or not (QUANTITY_PLUS_MIN_H <= hh <= QUANTITY_PLUS_MAX_H)
            ):
                continue
            aspect = ww / float(hh)
            fill = area / float(ww * hh)
            if not (0.65 <= aspect <= 1.45) or not (QUANTITY_PLUS_MIN_FILL <= fill <= QUANTITY_PLUS_MAX_FILL):
                continue

            local_cx = float(centroids[label_idx, 0])
            local_cy = float(centroids[label_idx, 1])
            patch_cx = int(round(local_cx))
            patch_cy = int(round(local_cy))
            abs_cx = int(round(x0 + (local_cx + 0.5) * x_ratio - 0.5))
            abs_cy = int(round(y0 + local_cy))

            if rad <= patch_cx < roi_w - rad and rad <= patch_cy < roi_h - rad:
                patch_v = roi_hsv[
                    patch_cy - rad : patch_cy + rad + 1,
                    patch_cx - rad : patch_cx + rad + 1,
                    2,
                ]
            elif h_scale >= 0.999:
                if abs_cx - rad < 0 or abs_cx + rad >= frame_w or abs_cy - rad < 0 or abs_cy + rad >= frame_h:
                    continue
                patch_v = cv2.cvtColor(
                    frame[abs_cy - rad : abs_cy + rad + 1, abs_cx - rad : abs_cx + rad + 1],
                    cv2.COLOR_BGR2HSV,
                )[:, :, 2]
            else:
                raw_rad = max(1, int(np.ceil(rad * h_scale)))
                if abs_cx - raw_rad < 0 or abs_cx + raw_rad >= frame_w or abs_cy - rad < 0 or abs_cy + rad >= frame_h:
                    continue
                raw_patch = frame[
                    abs_cy - rad : abs_cy + rad + 1,
                    abs_cx - raw_rad : abs_cx + raw_rad + 1,
                ]
                patch_bgr = cv2.resize(
                    raw_patch, (2 * rad + 1, 2 * rad + 1), interpolation=cv2.INTER_LINEAR,
                )
                patch_v = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]

            diag_v = float(patch_v[_PLUS_DIAG_MASK].mean())
            cross_v = float(patch_v[_PLUS_CROSS_MASK].mean())
            contrast = diag_v - cross_v
            if (
                diag_v < QUANTITY_PLUS_DIAG_MIN_VAL
                or cross_v > QUANTITY_PLUS_CROSS_MAX_VAL
                or contrast < QUANTITY_PLUS_CONTRAST_MIN
            ):
                continue

            if h_scale >= 0.999:
                box_x, box_w = x0 + lx, ww
                dist = float(np.hypot(abs_cx - expected_cx, abs_cy - expected_cy))
            else:
                raw_left = max(0, min(raw_w - 1, int(round(lx * x_ratio))))
                raw_right = max(raw_left + 1, min(raw_w, int(round((lx + ww) * x_ratio))))
                box_x = x0 + raw_left
                box_w = raw_right - raw_left
                dist = float(np.hypot(local_cx - expected_local_cx, abs_cy - expected_cy))

            candidate = QuantityPlusButton(
                click_point=(abs_cx, abs_cy),
                box=(box_x, y0 + ly, box_w, hh),
                contrast=contrast,
            )
            if best is None or dist < best[0] or (abs(dist - best[0]) < 1.0 and contrast > best[1]):
                best = (dist, contrast, candidate)

        return best[2] if best is not None else None

    @video_annotations.show_slider
    def detect_quantity_slider_knob(
        self,
        frame: Frame,
        cook_btn: CookStartButton | None = None,
        plus_btn: QuantityPlusButton | None = None,
    ) -> QuantitySliderKnob | None:
        """Detect the orange circular quantity slider knob left of the active `+` button.

        Returns `None` when `+` is dimmed/absent (already at MAX or max craftable) or no
        valid circular knob is found on the track. `drag_end` stops safely left of `+`
        so releasing the drag reaches MAX without leaving the cursor over `+`.
        """
        if frame.ndim != 3:
            return None
        plus = plus_btn if plus_btn is not None else self.detect_quantity_plus_button(frame, cook_btn)
        if plus is None:
            return None

        frame_h, frame_w = frame.shape[:2]
        scale = self.horizontal_scale()
        plus_cx, plus_cy = plus.click_point
        x0 = max(0, plus_cx - int(round(QUANTITY_SLIDER_ROI_LEFT_OFFSET * scale)))
        x1 = min(frame_w, plus_cx - int(round(QUANTITY_SLIDER_ROI_RIGHT_OFFSET * scale)))
        y0 = max(0, plus_cy - QUANTITY_SLIDER_ROI_HALF_H)
        y1 = min(frame_h, plus_cy + QUANTITY_SLIDER_ROI_HALF_H)

        min_w = max(8, int(round(QUANTITY_SLIDER_MIN_W * scale)))
        max_w = max(min_w + 1, int(round(QUANTITY_SLIDER_MAX_W * scale)))
        min_area = max(140, int(round(QUANTITY_SLIDER_MIN_AREA * scale)))
        if x1 - x0 < min_w or y1 - y0 < QUANTITY_SLIDER_MIN_H:
            return None

        roi_hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        orange = (
            (roi_hsv[:, :, 0] >= QUANTITY_SLIDER_ORANGE_H_MIN)
            & (roi_hsv[:, :, 0] <= QUANTITY_SLIDER_ORANGE_H_MAX)
            & (roi_hsv[:, :, 1] >= QUANTITY_SLIDER_ORANGE_S_MIN)
            & (roi_hsv[:, :, 2] >= QUANTITY_SLIDER_ORANGE_V_MIN)
        ).astype(np.uint8)
        opened = cv2.morphologyEx(orange, cv2.MORPH_OPEN, _SLIDER_OPEN_KERNEL)
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(opened)
        if num_labels <= 1:
            return None

        drag_end_x = max(0, min(frame_w - 1, plus_cx - int(round(QUANTITY_SLIDER_END_OFFSET * scale))))
        best: tuple[int, float, QuantitySliderKnob] | None = None

        for label_idx in range(1, num_labels):
            lx = int(stats[label_idx, cv2.CC_STAT_LEFT])
            ly = int(stats[label_idx, cv2.CC_STAT_TOP])
            ww = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            hh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if (
                area < min_area
                or not (min_w <= ww <= max_w)
                or not (QUANTITY_SLIDER_MIN_H <= hh <= QUANTITY_SLIDER_MAX_H)
            ):
                continue
            fill = area / float(ww * hh)
            if fill < QUANTITY_SLIDER_MIN_FILL:
                continue

            abs_cx = int(round(x0 + float(centroids[label_idx, 0])))
            abs_cy = int(round(y0 + float(centroids[label_idx, 1])))
            dy = abs(abs_cy - plus_cy)
            if dy > QUANTITY_SLIDER_MAX_DY:
                continue

            candidate = QuantitySliderKnob(
                center=(abs_cx, abs_cy),
                box=(x0 + lx, y0 + ly, ww, hh),
                drag_end=(max(abs_cx, drag_end_x), plus_cy),
            )
            if best is None or area > best[0] or (area == best[0] and dy < best[1]):
                best = (area, float(dy), candidate)

        return best[2] if best is not None else None

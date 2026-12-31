"""The dialog ``本次烹饪会使用高品质的食材，是否确认？``: whether it is open, and where its two buttons are.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.game_view import panel_x
from obsyc.agent.img_types import Frame
from obsyc.agent.template_detector import TemplateDetector, best_match, read_template

HQ_TITLE_ROI = (410, 118, 460, 62)
HQ_CANCEL_ROI = (400, 548, 260, 78)
HQ_CANCEL_FALLBACK = (531, 588)
HQ_CONFIRM_FALLBACK = (753, 588)
HQ_CONFIRM_BUTTON_DX = 224
HQ_TITLE_CC_THRESHOLD = 0.72
HQ_CANCEL_CC_THRESHOLD = 0.72
HQ_STRUCTURAL_TITLE_CC = 0.58
HQ_STRUCTURAL_CANCEL_CC = 0.65


@dataclass(frozen=True)
class HighQualityWarningHit:
    cancel_point: tuple[int, int]
    confirm_point: tuple[int, int]
    title_score: float
    cancel_score: float
    structural_match: bool
    name = "高品质食材确认弹窗"

    @property
    def kind(self) -> Literal["high_quality"]:
        return "high_quality"


class QualityWarning(TemplateDetector):
    """Told by its words, or by its shape: a dark header, a cream body and two dark buttons."""

    @cached_property
    def _warnings(self) -> tuple[tuple[Frame, Frame], ...]:
        """Title and cancel button of each language."""
        return tuple(
            (title, cancel) for suffix in ("", "_en")
            if (title := read_template(f"cooking/cook_hq_title{suffix}")) is not None
            and (cancel := read_template(f"cooking/cook_hq_cancel{suffix}")) is not None
        )

    @property
    def warning_ready(self) -> bool:
        return bool(self._warnings)

    @staticmethod
    def _check_hq_modal_bands(
        f: Frame,
        px: Callable[[int], int],
        vertical_scale: float,
    ) -> bool:
        def py(value: int) -> int:
            if vertical_scale >= 0.999:
                return value
            return max(0, min(720, round(360 + (value - 360) * vertical_scale)))

        # 1. Dark brown-grey header bar on left/right sides away from centered title text.
        hdr_l = f[py(138):py(172), px(245):px(370)]
        hdr_r = f[py(138):py(172), px(910):px(1035)]
        hdr_ref = np.array((61.0, 65.0, 67.0), dtype=np.float32)
        hdr_l_ok = float((np.linalg.norm(hdr_l - hdr_ref, axis=2) <= 28.0).mean())
        hdr_r_ok = float((np.linalg.norm(hdr_r - hdr_ref, axis=2) <= 28.0).mean())
        if hdr_l_ok < 0.70 or hdr_r_ok < 0.70:
            return False

        # 2. Opaque cream modal body below the ingredient rows.
        body = f[py(430):py(535), px(260):px(1020)]
        cream_ref = np.array((212.0, 234.0, 236.0), dtype=np.float32)
        cream_ok = float((np.linalg.norm(body - cream_ref, axis=2) <= 28.0).mean())
        if cream_ok < 0.70:
            return False

        # 3. Dual dark pill buttons at the bottom of the modal (`取消` left, `开始烹饪` right).
        btn_ref = np.array((42.0, 46.0, 53.0), dtype=np.float32)
        left_btn = f[py(570):py(605), px(435):px(620)]
        right_btn = f[py(570):py(605), px(660):px(845)]
        left_ok = float((np.linalg.norm(left_btn - btn_ref, axis=2) <= 30.0).mean())
        right_ok = float((np.linalg.norm(right_btn - btn_ref, axis=2) <= 30.0).mean())
        return left_ok >= 0.55 and right_ok >= 0.55

    def _match_hq_modal_scale(self, frame: Frame) -> float | None:
        """Return the matched vertical scale for the centered high-quality confirm modal, or None."""
        f = frame.astype(np.float32)
        px = lambda value: panel_x(value, self.horizontal_scale())  # noqa: E731
        sy = self.vertical_scale()
        if self._check_hq_modal_bands(f, px, sy):
            return sy
        if sy < 0.999 and self._check_hq_modal_bands(f, px, 1.0):
            return 1.0
        return None

    def detect_high_quality_warning(
        self,
        frame: Frame,
        *,
        allow_structural_fallback: bool = False,
    ) -> HighQualityWarningHit | None:
        """Detect `本次烹饪会使用高品质的食材，是否确认？` modal and locate its `取消` button."""
        if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None

        if not self._warnings:
            return None
        scale = self.horizontal_scale()
        tx, ty, tw, th = self.panel_roi(HQ_TITLE_ROI, vertical_anchors=(360,))
        cx, cy, cw, ch = self.panel_roi(HQ_CANCEL_ROI, vertical_anchors=(360,))
        t_gray = cv2.cvtColor(frame[ty : ty + th, tx : tx + tw], cv2.COLOR_BGR2GRAY)
        c_gray = cv2.cvtColor(frame[cy : cy + ch, cx : cx + cw], cv2.COLOR_BGR2GRAY)
        # Keep each title paired with its own localized cancel button.
        title_cc, cancel_template = max(
            ((best_match(t_gray, self._scaled(title))[0], cancel) for title, cancel in self._warnings),
            key=lambda pair: pair[0],
        )
        hq_cancel_gray = self._scaled(cancel_template)
        cancel_cc, lx, ly = best_match(c_gray, hq_cancel_gray)
        cancel_point = HQ_CANCEL_FALLBACK
        confirm_point = HQ_CONFIRM_FALLBACK
        if cancel_cc >= HQ_STRUCTURAL_CANCEL_CC:
            cth, ctw = hq_cancel_gray.shape[:2]
            cancel_point = (int(cx + lx + ctw // 2), int(cy + ly + cth // 2))
            # Both buttons live inside the centred panel: scale the offset and the
            # clamp bounds with the same horizontal squeeze used for the ROI above.
            dx = panel_x(HQ_CONFIRM_BUTTON_DX, scale) - panel_x(0, scale)
            confirm_point = (
                int(min(panel_x(840, scale), max(panel_x(665, scale),
                                                  cancel_point[0] + dx))),
                int(cancel_point[1]),
            )

        structural_scale = self._match_hq_modal_scale(frame)
        structural = structural_scale is not None
        matched = (
            (title_cc >= HQ_TITLE_CC_THRESHOLD and cancel_cc >= HQ_CANCEL_CC_THRESHOLD)
            or (structural and (title_cc >= HQ_STRUCTURAL_TITLE_CC or cancel_cc >= HQ_STRUCTURAL_CANCEL_CC))
            or (allow_structural_fallback and structural)
        )
        if not matched:
            return None

        if cancel_cc >= HQ_STRUCTURAL_CANCEL_CC:
            video_annotations.publish_frame_boxes(
                frame, ((cx + lx, cy + ly, hq_cancel_gray.shape[1], hq_cancel_gray.shape[0]),),
                label=video_annotations.Label.WARNING, scores=(cancel_cc,),
            )
        # Fallback points are calibrated 1280x720 panel coordinates; detected points are
        # already in the frame. Map only the fallbacks so every consumer gets frame-space
        # coordinates and `Runtime.click` stays correct.
        fallback_y = (
            round(360 + (HQ_CANCEL_FALLBACK[1] - 360) * structural_scale)
            if structural_scale is not None and structural_scale < 0.999
            else HQ_CANCEL_FALLBACK[1]
        )
        if cancel_point is HQ_CANCEL_FALLBACK or cancel_point == HQ_CANCEL_FALLBACK:
            cancel_point = (panel_x(HQ_CANCEL_FALLBACK[0], scale), fallback_y)
        if confirm_point is HQ_CONFIRM_FALLBACK or confirm_point == HQ_CONFIRM_FALLBACK:
            confirm_point = (panel_x(HQ_CONFIRM_FALLBACK[0], scale), fallback_y)

        return HighQualityWarningHit(
            cancel_point=cancel_point,
            confirm_point=confirm_point,
            title_score=title_cc,
            cancel_score=cancel_cc,
            structural_match=structural,
        )

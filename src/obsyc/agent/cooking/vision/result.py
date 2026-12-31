"""The title over the dish that was just cooked, at the top left of the showcase."""
from __future__ import annotations

from functools import cached_property
from typing import Literal

import cv2

from obsyc.agent.img_types import Frame
from obsyc.agent.template_detector import TemplateDetector, best_match, read_template, read_templates

RESULT_TITLE_ROI = (20, 12, 330, 80)
RESULT_TITLE_CC_THRESHOLD = 0.80


class ResultTitle(TemplateDetector):
    @cached_property
    def _miracle_markers(self) -> tuple[Frame, ...]:
        return read_templates("cooking/cook_miracle_fork", "cooking/cook_miracle_feast_en")

    @cached_property
    def _perfect(self) -> Frame | None:
        return read_template("cooking/cook_perfect_en")

    def detect_result_title(self, frame: Frame) -> Literal["miracle_feast", "perfect"] | None:
        """The tilted fork precedes both Chinese and English titles."""
        x, y, w, h = self.hud_roi(RESULT_TITLE_ROI, vertical_anchors=(0,))
        if frame.ndim != 3 or frame.shape[0] < y + h or frame.shape[1] < x + w:
            return None
        gray = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        for marker in self._miracle_markers:
            score, _, _ = best_match(gray, self._scaled(marker))
            if score >= RESULT_TITLE_CC_THRESHOLD:
                return "miracle_feast"
        if self._perfect is not None:
            score, _, _ = best_match(gray, self._scaled(self._perfect))
            if score >= RESULT_TITLE_CC_THRESHOLD:
                return "perfect"
        return None

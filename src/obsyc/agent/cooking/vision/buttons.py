"""The action button at the bottom right of the cooking screens: ``开始烹饪``, ``食材不足`` in its place
when the ingredients do not suffice, and ``探索菜肴`` for a dish that is not learned yet.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache, cached_property
from typing import Literal

import cv2

from obsyc.agent import video_annotations
from obsyc.agent.img_types import Frame
from obsyc.agent.template_detector import TemplateDetector, TemplateHit, best_match, read_template, read_templates

COOK_START_BTN_ROI = (1030, 632, 230, 72)

COOK_START_CC_THRESHOLD = 0.72
DISABLED_FORK_WIDTH = 30
DISABLED_FORK_CC_THRESHOLD = 0.88
DISABLED_FORK_MAX_ERROR = 0.045
COOK_START_YELLOW_MIN_RATIO = 0.45
COOK_START_YELLOW_MIN_SAT = 75
COOK_START_DIMMED_MIN_SAT = 65
COOK_START_DIMMED_MIN_VAL = 45
COOK_START_BRIGHT_MIN_VAL = 190
COOK_EXPLORE_CC_THRESHOLD = 0.72


@dataclass(frozen=True)
class CookStartButton:
    click_point: tuple[int, int]
    box: tuple[int, int, int, int]
    score: float
    yellow_ratio: float
    enabled: bool
    kind: Literal["start", "start_hq", "insufficient"] = "start"
    dimmed_yellow_ratio: float = 0.0

    @property
    def dimmed(self) -> bool:
        """True when an active yellow `开始烹饪` button is temporarily darkened by a modal scrim or fade."""
        return (
            self.kind != "insufficient"
            and not self.enabled
            and (self.yellow_ratio + self.dimmed_yellow_ratio) >= COOK_START_YELLOW_MIN_RATIO
        )


class CookButtons(TemplateDetector):
    @cached_property
    def _starts(self) -> tuple[tuple[Literal["start", "start_hq"], Frame], ...]:
        variants: tuple[tuple[Literal["start", "start_hq"], str], ...] = (
            ("start", "start_btn"), ("start_hq", "start_btn_hq"), ("start", "start_btn_en"),
        )
        return tuple(
            (kind, template)
            for kind, name in variants
            if (template := read_template(f"cooking/cook_{name}")) is not None
        )

    @cached_property
    def _insufficient(self) -> tuple[Frame, ...]:
        return read_templates("cooking/cook_insufficient_btn", "cooking/cook_insufficient_btn_en")

    @cached_property
    def _explore(self) -> tuple[Frame, ...]:
        return read_templates("cooking/cook_explore_btn", "cooking/cook_explore_btn_en")

    @property
    def menu_ready(self) -> bool:
        return bool(self._starts)

    @property
    def explore_ready(self) -> bool:
        return bool(self._explore)

    @video_annotations.show_button
    def detect_cook_button(self, frame: Frame) -> CookStartButton | None:
        """Detect bottom-right `开始烹饪` (normal or HQ-tinted) or disabled `食材不足` button."""
        if not self.menu_ready or frame.ndim != 3:
            return None
        # The bottom-right cook controls keep their distance to the right screen edge;
        # treating them as a centred panel pushes the ROI ~160px left on 21:9.
        rx, ry, rw, rh = self.hud_roi(COOK_START_BTN_ROI, vertical_anchors=(720,))
        if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None

        crop_bgr = frame[ry : ry + rh, rx : rx + rw]
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

        starts = ((kind, self._scaled(raw)) for kind, raw in self._starts)
        (best_cc, lx, ly), best_kind, best_tpl = max(
            ((best_match(crop_gray, tpl), kind, tpl) for kind, tpl in starts),
            key=lambda hit: hit[0][0],
        )
        if best_cc >= COOK_START_CC_THRESHOLD:
            th, tw = best_tpl.shape[:2]
            patch_bgr = crop_bgr[ly : ly + th, lx : lx + tw]
            hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
            hue_ok = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 32)
            yellow = hue_ok & (hsv[:, :, 1] >= COOK_START_YELLOW_MIN_SAT) & (hsv[:, :, 2] >= COOK_START_BRIGHT_MIN_VAL)
            dimmed_yellow = (
                hue_ok
                & (hsv[:, :, 1] >= COOK_START_DIMMED_MIN_SAT)
                & (hsv[:, :, 2] >= COOK_START_DIMMED_MIN_VAL)
                & (hsv[:, :, 2] < COOK_START_BRIGHT_MIN_VAL)
            )
            yellow_ratio = float(yellow.mean())
            dimmed_yellow_ratio = float(dimmed_yellow.mean())
            abs_x = rx + lx
            abs_y = ry + ly
            return CookStartButton(
                click_point=(int(abs_x + tw // 2), int(abs_y + th // 2)),
                box=(abs_x, abs_y, tw, th),
                score=best_cc,
                yellow_ratio=yellow_ratio,
                enabled=yellow_ratio >= COOK_START_YELLOW_MIN_RATIO,
                kind=best_kind,
                dimmed_yellow_ratio=dimmed_yellow_ratio,
            )

        if not self._insufficient:
            return None
        (score, lx, ly), disabled = max(
            ((best_match(crop_gray, tpl), tpl) for tpl in map(self._scaled, self._insufficient)),
            key=lambda hit: hit[0][0],
        )
        th, tw = disabled.shape[:2]
        if score < COOK_START_CC_THRESHOLD:
            # Localized labels differ. The fork badge remains in place, but also
            # appears on enabled buttons, so require its disabled brightness too.
            fork_width = max(1, round(DISABLED_FORK_WIDTH * self.horizontal_scale()))
            fork = disabled[:, :fork_width]
            score, lx, ly = best_match(crop_gray[:, : rw - tw + fork_width], fork)
            if score < DISABLED_FORK_CC_THRESHOLD:
                return None
            badge = crop_gray[ly : ly + th, lx : lx + fork_width]
            error = cv2.matchTemplate(badge, fork, cv2.TM_SQDIFF_NORMED)
            if error[0, 0] > DISABLED_FORK_MAX_ERROR:
                return None
        if float(crop_gray[ly : ly + th, lx : lx + tw].std()) < 10.0:
            return None
        x, y = rx + lx, ry + ly
        return CookStartButton(
            click_point=(x + tw // 2, y + th // 2),
            box=(x, y, tw, th),
            score=score,
            yellow_ratio=0.0,
            enabled=False,
            kind="insufficient",
        )

    def detect_explore_button(self, frame: Frame) -> TemplateHit | None:
        """Detect bottom-right `? 探索菜肴` button on unmastered recipe exploration screens."""
        if not self.explore_ready or frame.ndim != 3:
            return None
        rx, ry, rw, rh = self.hud_roi(COOK_START_BTN_ROI, vertical_anchors=(720,))
        if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None

        crop_bgr = frame[ry : ry + rh, rx : rx + rw]
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        (cc, lx, ly), template = max(
            ((best_match(crop_gray, tpl), tpl) for tpl in map(self._scaled, self._explore)),
            key=lambda hit: hit[0][0],
        )
        if cc < COOK_EXPLORE_CC_THRESHOLD:
            return None

        th, tw = template.shape[:2]
        patch_bgr = crop_bgr[ly : ly + th, lx : lx + tw]
        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        teal = (
            (hsv[:, :, 0] >= 80)
            & (hsv[:, :, 0] <= 105)
            & (hsv[:, :, 1] >= 80)
            & (hsv[:, :, 2] >= 120)
        )
        abs_x = rx + lx
        abs_y = ry + ly
        video_annotations.publish_frame_boxes(
            frame, ((abs_x, abs_y, tw, th),), label=video_annotations.Label.BUTTON, scores=(cc,),
        )
        return TemplateHit(
            kind="explore_menu",
            click_point=(int(abs_x + tw // 2), int(abs_y + th // 2)),
            primary_score=cc,
            secondary_score=float(teal.mean()),
        )


@cache
def buttons_at(scales: tuple[float, float]) -> CookButtons:
    """The detector for the pictures of a window with this squeeze, for whoever has no more than one of them."""
    return CookButtons(horizontal_scale_fn=lambda: scales[0], vertical_scale_fn=lambda: scales[1])


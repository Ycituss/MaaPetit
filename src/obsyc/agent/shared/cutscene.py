"""Cutscenes the player may skip.

``SkipBadge`` sees the badge ``[Esc] 跳过 ⏭`` in the top-right corner. Cooking, crafting, travel and the story
all show the same one, so it does not say whose cutscene runs. ``CutsceneFollower`` presses Esc only at one
that follows its own menu, for the resident assist, which watches while the player plays. A task that started
the cutscene itself knows whose it is: it turns the gate off, or only asks for the badge.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.img_types import Frame, MaskBool
from obsyc.agent.template_detector import (
    TemplateDetector,
    TemplateHit,
    best_match,
    fit_mask,
    fit_template,
    read_template,
)

# Normalized 1280x720 ROI with generous margins around the calibrated position.
SKIP_ROI = (1080, 10, 195, 75)

# Thresholds calibrated with >0.32 separation margin against 1,300+ historical non-cooking frames.
SKIP_ESC_CC_THRESHOLD = 0.78
SKIP_ESC_SQ_THRESHOLD = 0.80
SKIP_ICON_CC_THRESHOLD = 0.76
SKIP_ICON_CONTRAST_MIN = 40.0
SKIP_DX_MIN = 70
SKIP_DX_MAX = 122
SKIP_DY_MAX = 5


@dataclass(frozen=True)
class _SkipTemplates:
    esc_bgr: Frame
    esc_mask3: Frame
    icon_gray: Frame
    icon_alpha: Frame
    icon_fill_mask: MaskBool | None
    icon_outline_mask: MaskBool | None

    def fit(self, sx: float, sy: float) -> _SkipTemplates:
        def pixels(mask: MaskBool | None) -> MaskBool | None:
            return None if mask is None else fit_mask(mask.astype(np.uint8), sx, sy).astype(bool)

        return _SkipTemplates(
            esc_bgr=fit_template(self.esc_bgr, sx, sy),
            esc_mask3=fit_mask(self.esc_mask3, sx, sy),
            icon_gray=fit_template(self.icon_gray, sx, sy),
            icon_alpha=fit_mask(self.icon_alpha, sx, sy),
            icon_fill_mask=pixels(self.icon_fill_mask),
            icon_outline_mask=pixels(self.icon_outline_mask),
        )


def _load_skip() -> _SkipTemplates | None:
    esc_raw = read_template("cooking/cook_skip_esc", cv2.IMREAD_UNCHANGED)
    ico_raw = read_template("cooking/cook_skip_icon", cv2.IMREAD_UNCHANGED)
    if esc_raw is None or ico_raw is None or esc_raw.shape[2:] != (4,) or ico_raw.shape[2:] != (4,):
        return None
    esc_bgr = np.ascontiguousarray(esc_raw[:, :, :3])
    esc_alpha = np.ascontiguousarray(esc_raw[:, :, 3])
    esc_mask3 = np.ascontiguousarray(cv2.merge([esc_alpha, esc_alpha, esc_alpha]))
    bgr = np.ascontiguousarray(ico_raw[:, :, :3])
    alpha = np.ascontiguousarray(ico_raw[:, :, 3])
    icon_gray = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    # Separate bright cream interior of ⏭ from its darker outline for contrast verification.
    fill = (alpha > 0) & (bgr[:, :, 2] > 180) & (bgr[:, :, 1] > 190) & (bgr[:, :, 0] > 160)
    outline = (alpha > 0) & (~fill)
    fill_mask = fill if int(fill.sum()) >= 30 and int(outline.sum()) >= 20 else None
    outline_mask = outline if fill_mask is not None else None
    return _SkipTemplates(
        esc_bgr=esc_bgr,
        esc_mask3=esc_mask3,
        icon_gray=icon_gray,
        icon_alpha=alpha,
        icon_fill_mask=fill_mask,
        icon_outline_mask=outline_mask,
    )


class SkipBadge(TemplateDetector):
    """Matches both the opaque ``[Esc]`` keycap and the ``⏭`` icon at a consistent alignment, whatever
    the light of the scene behind them."""

    @cached_property
    def _skip(self) -> _SkipTemplates | None:
        return _load_skip()

    @property
    def skip_ready(self) -> bool:
        return self._skip is not None

    def _scaled_skip(self) -> _SkipTemplates | None:
        """Skip templates *and their masks* re-baked for the current squeeze."""
        return None if self._skip is None else self._at_squeeze(self._skip, _SkipTemplates.fit)

    def detect_skip(self, frame: Frame) -> TemplateHit | None:
        """Detect top-right `[Esc] 跳过 ⏭` while a cutscene runs."""
        skip = self._scaled_skip()
        if skip is None or frame.ndim != 3:
            return None
        esc_bgr, esc_mask3 = skip.esc_bgr, skip.esc_mask3
        icon_gray = skip.icon_gray
        scale = self.horizontal_scale()
        rx, ry, rw, rh = self.hud_roi(SKIP_ROI, vertical_anchors=(0,))
        if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None

        crop_bgr = frame[ry : ry + rh, rx : rx + rw]
        esc_cc, ex, ey = best_match(crop_bgr, esc_bgr, esc_mask3)
        if esc_cc < SKIP_ESC_CC_THRESHOLD:
            return None

        eh, ew = esc_bgr.shape[:2]
        esc_patch = crop_bgr[ey : ey + eh, ex : ex + ew]
        sq_res = cv2.matchTemplate(esc_patch, esc_bgr, cv2.TM_SQDIFF_NORMED, mask=esc_mask3)
        esc_sq = 1.0 - float(np.nan_to_num(sq_res[0, 0], nan=1.0, posinf=1.0, neginf=1.0))
        if esc_sq < SKIP_ESC_SQ_THRESHOLD:
            return None

        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        ico_cc, ix, iy = best_match(crop_gray, icon_gray, skip.icon_alpha)
        if ico_cc < SKIP_ICON_CC_THRESHOLD:
            return None

        dx = ix - ex
        dy = abs(iy - ey)
        # The gap between the `[Esc]` keycap and `⏭` narrows with the horizontal squeeze.
        if not (SKIP_DX_MIN * scale <= dx <= SKIP_DX_MAX * scale and dy <= SKIP_DY_MAX):
            return None

        ih, iw = icon_gray.shape[:2]
        ico_patch = crop_gray[iy : iy + ih, ix : ix + iw]
        if skip.icon_fill_mask is not None and skip.icon_outline_mask is not None:
            fill_mean = float(ico_patch[skip.icon_fill_mask].mean())
            outline_mean = float(ico_patch[skip.icon_outline_mask].mean())
            if (fill_mean - outline_mean) < SKIP_ICON_CONTRAST_MIN:
                return None

        abs_ex, abs_ey = rx + ex, ry + ey
        abs_ix, abs_iy = rx + ix, ry + iy
        # Click directly on `跳过` centered between `[Esc]` right edge and `⏭` left edge.
        click_x = (abs_ex + ew + abs_ix) // 2
        click_y = (abs_ey + eh // 2 + abs_iy + ih // 2) // 2
        video_annotations.publish_frame_boxes(
            frame, ((abs_ex, abs_ey, ew, eh), (abs_ix, abs_iy, iw, ih)),
            label=video_annotations.Label.SKIP, scores=(min(esc_cc, esc_sq), ico_cc),
        )
        return TemplateHit(
            kind="skip",
            click_point=(int(click_x), int(click_y)),
            primary_score=min(esc_cc, esc_sq),
            secondary_score=ico_cc,
        )


class SkipVision(Protocol):
    def detect_skip(self, frame: Frame) -> TemplateHit | None: ...


@dataclass(frozen=True)
class CutsceneStep:
    """What to do on one picture (``none``, ``esc`` or ``click``), and what was seen on it."""

    action: str
    kind: str
    cooldown: float = 0.0
    primary_score: float = 0.0
    secondary_score: float = 0.0
    click_point: tuple[int, int] | None = None


class CutsceneFollower:
    """Follows the cutscenes that one menu starts, and no others.

    The badge alone may not be acted on: story, event and travel cutscenes show the same one. Seeing the
    menu opens the gate for ``menu_arm_window`` seconds; it shuts when they are over and as soon as the
    3D world's `Tab` HUD is back. A dialogue only pauses it. Without ``require_menu_gate`` it is always open.

    Once the badge was pressed a sequence runs (``active``), for ``post_skip_window`` seconds at most. What
    comes after the badge, up to the page that ends the sequence, is what a subclass knows."""

    def __init__(
        self,
        vision: SkipVision,
        *,
        require_menu_gate: bool,
        menu_arm_window: float,
        post_skip_window: float,
        skip_cooldown: float,
    ):
        self._skip_vision = vision
        self.require_menu_gate = require_menu_gate
        self.menu_arm_window = menu_arm_window
        self.post_skip_window = post_skip_window
        self.skip_cooldown = skip_cooldown
        self.phase = "idle"
        self._menu_armed_until = 0.0
        self._armed_until = 0.0
        self._misses = 0  # pictures in a row without the last page
        self._presses = 0  # of the last page

    @property
    def active(self) -> bool:
        return self.phase != "idle"

    def arm(self, now: float) -> None:
        """The menu is open: the cutscene that follows it is its own."""
        self._menu_armed_until = now + self.menu_arm_window

    def is_menu_armed(self, now: float) -> bool:
        return (not self.require_menu_gate) or (now <= self._menu_armed_until)

    def reset(self) -> None:
        self._disarm_sequence()
        self._menu_armed_until = 0.0

    def _disarm_sequence(self) -> None:
        self.phase = "idle"
        self._armed_until = 0.0
        self._misses = 0
        self._presses = 0

    # ── pieces of a step ────────────────────────────────────────────────
    def _held_back(self, frame: Frame, now: float, *, tab_visible: bool, dialogue_active: bool) -> CutsceneStep | None:
        """The whole step when there is nothing to look for on this picture."""
        if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return CutsceneStep("none", self.phase)
        if dialogue_active:
            if self.active and now > self._armed_until:
                self._disarm_sequence()
            return CutsceneStep("none", self.phase)
        if tab_visible:
            was_active = self.active
            self.reset()
            return CutsceneStep("none", "done" if was_active else "idle")
        if self._menu_armed_until > 0.0 and now > self._menu_armed_until:
            self._menu_armed_until = 0.0
        return None

    def _menu_seen(self, now: float, kind: str, primary_score: float = 0.0, secondary_score: float = 0.0) -> CutsceneStep:
        """The menu opens the gate and ends a sequence that led back to it."""
        was_active = self.active
        self._disarm_sequence()
        self.arm(now)
        return CutsceneStep("none", "done" if was_active else kind,
                            primary_score=primary_score, secondary_score=secondary_score)

    def _skip_step(self, frame: Frame) -> CutsceneStep | None:
        hit = self._skip_vision.detect_skip(frame)
        if hit is None:
            return None
        return CutsceneStep("esc", "skip", cooldown=self.skip_cooldown,
                            primary_score=hit.primary_score, secondary_score=hit.secondary_score)

    def _last_page_gone(self) -> bool:
        """Whether the pressed last page is missing for the second picture in a row."""
        self._misses += 1
        return self._misses >= 2

    # ── what was done ───────────────────────────────────────────────────
    def _badge_pressed(self, now: float, phase: str) -> None:
        self.phase = phase
        self._armed_until = now + self.post_skip_window
        self._misses = 0
        self._presses = 0

    def _last_page_pressed(self, now: float, phase: str, window: float) -> None:
        """The page has ``window`` seconds from its first press to go away."""
        if self.phase != phase:
            self.phase = phase
            self._armed_until = now + window
            self._presses = 1
        else:
            self._presses += 1
        self._misses = 0

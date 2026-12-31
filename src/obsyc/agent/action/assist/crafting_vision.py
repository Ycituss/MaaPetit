"""Shared OpenCV crafting assist vision helpers for 《星布谷地》(Petit Planet).

Kept in a registration-free module so resident assist (`action/assist/kinds/cutscenes.py`)
and offline unit tests can import it cleanly without re-running `@agent_action`.

Detects:
1. Crafting detail screen confirmation button (`确认制作`) in the bottom-right:
   used strictly as a menu gate to arm crafting cutscene skipping, keeping all
   unrelated story/event/travel `[Esc] 跳过` cutscenes untouched.
2. Crafting cutscene skip prompt (`[Esc] 跳过 ⏭`) in the top-right corner, with the
   ``SkipBadge`` every cutscene shares.
3. Crafting completion screen (`制作完成` banner + `继续制作` button):
   requires both the top-left golden `制作完成` banner and bottom-right dark
   `继续制作` pill button to match simultaneously before clicking `继续制作`
   (returning directly to the workbench item list without increasing clicks for
   users who want to exit).
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cached_property

import cv2
import numpy as np

from obsyc.agent import video_annotations
from obsyc.agent.img_types import Frame
from obsyc.agent.shared.cutscene import CutsceneFollower, CutsceneStep, SkipBadge
from obsyc.agent.template_detector import TemplateDetector, TemplateHit, best_match, read_template


# Normalized 1280x720 ROIs with generous margins around calibrated UI positions.
CONFIRM_BTN_ROI = (940, 620, 260, 90)
DONE_TITLE_ROI = (90, 70, 240, 95)
CONTINUE_BTN_ROI = (680, 595, 240, 90)

# Thresholds calibrated with >0.43 separation margin against 1,000+ historical non-crafting frames.
CONFIRM_CC_THRESHOLD = 0.76
DONE_TITLE_CC_THRESHOLD = 0.76
CONTINUE_CC_THRESHOLD = 0.76

DARK_PILL_MIN_RATIO = 0.40
DARK_PILL_BRIGHT_TEXT_MIN_RATIO = 0.04
DARK_PILL_MIN_STD = 18.0

DONE_BANNER_YELLOW_MIN_RATIO = 0.40
DONE_BANNER_MIN_STD = 16.0


def _read_gray(name: str) -> Frame | None:
    image = read_template(name, cv2.IMREAD_COLOR)
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class CraftingVision(TemplateDetector):
    """Fast (<1ms) detector for workbench crafting detail, skip cutscene, and completion screens."""

    def __init__(
        self,
        *,
        skip_vision: SkipBadge | None = None,
        horizontal_scale_fn: Callable[[], float] | None = None,
    ):
        super().__init__(horizontal_scale_fn=horizontal_scale_fn)
        self._skip_vision = skip_vision if skip_vision is not None else SkipBadge(horizontal_scale_fn=horizontal_scale_fn)

    @cached_property
    def _confirm_gray(self) -> Frame | None:
        return _read_gray("exploration/craft_confirm_btn")

    @cached_property
    def _complete(self) -> tuple[Frame, Frame] | None:
        """The banner `制作完成` and the button `继续制作`."""
        title, cont = _read_gray("exploration/craft_done_title"), _read_gray("exploration/craft_continue_btn")
        return (title, cont) if title is not None and cont is not None else None

    @property
    def skip_ready(self) -> bool:
        return self._skip_vision.skip_ready

    @property
    def confirm_ready(self) -> bool:
        return self._confirm_gray is not None

    @property
    def complete_ready(self) -> bool:
        return self._complete is not None

    @property
    def ready(self) -> bool:
        return self.skip_ready and self.confirm_ready and self.complete_ready

    @staticmethod
    def _verify_dark_pill_patch(patch_bgr: Frame, patch_gray: Frame) -> float | None:
        """Verify dark charcoal pill interior with crisp light text; returns dark pixel ratio or None."""
        if patch_bgr.size == 0 or float(patch_gray.std()) < DARK_PILL_MIN_STD:
            return None
        dark = (
            (patch_bgr[:, :, 0] <= 115)
            & (patch_bgr[:, :, 1] <= 115)
            & (patch_bgr[:, :, 2] <= 120)
        )
        dark_ratio = float(dark.mean())
        if dark_ratio < DARK_PILL_MIN_RATIO:
            return None
        bright_ratio = float((patch_gray >= 150).mean())
        if bright_ratio < DARK_PILL_BRIGHT_TEXT_MIN_RATIO:
            return None
        return dark_ratio

    @staticmethod
    def _verify_gold_banner_patch(patch_bgr: Frame, patch_gray: Frame) -> float | None:
        """Verify golden-yellow `制作完成` ribbon banner with dark text; returns yellow ratio or None."""
        if patch_bgr.size == 0 or float(patch_gray.std()) < DONE_BANNER_MIN_STD:
            return None
        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        yellow = (
            (hsv[:, :, 0] >= 14)
            & (hsv[:, :, 0] <= 34)
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 170)
        )
        yellow_ratio = float(yellow.mean())
        if yellow_ratio < DONE_BANNER_YELLOW_MIN_RATIO:
            return None
        return yellow_ratio

    def detect_confirm_button(self, frame: Frame) -> TemplateHit | None:
        """Detect bottom-right `确认制作` button on the crafting detail screen."""
        if self._confirm_gray is None or frame.ndim != 3:
            return None
        rx, ry, rw, rh = self.hud_roi(CONFIRM_BTN_ROI)
        if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None
        confirm_gray = self._scaled(self._confirm_gray)
        crop_bgr = frame[ry : ry + rh, rx : rx + rw]
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        cc, lx, ly = best_match(crop_gray, confirm_gray)
        if cc < CONFIRM_CC_THRESHOLD:
            return None
        th, tw = confirm_gray.shape[:2]
        patch_bgr = crop_bgr[ly : ly + th, lx : lx + tw]
        patch_gray = crop_gray[ly : ly + th, lx : lx + tw]
        dark_ratio = self._verify_dark_pill_patch(patch_bgr, patch_gray)
        if dark_ratio is None:
            return None
        abs_x, abs_y = rx + lx, ry + ly
        video_annotations.publish_frame_boxes(
            frame, ((abs_x, abs_y, tw, th),), label=video_annotations.Label.CONFIRM, scores=(cc,),
        )
        return TemplateHit(
            kind="confirm",
            click_point=(int(abs_x + tw // 2), int(abs_y + th // 2)),
            primary_score=cc,
            secondary_score=dark_ratio,
        )

    def detect_skip(self, frame: Frame) -> TemplateHit | None:
        """Detect top-right `[Esc] 跳过 ⏭` on the crafting cutscene."""
        return self._skip_vision.detect_skip(frame)

    def detect_complete(self, frame: Frame) -> TemplateHit | None:
        """Detect `制作完成` top-left golden banner + bottom-right `继续制作` button."""
        if self._complete is None or frame.ndim != 3:
            return None
        done_title, continue_btn = (self._scaled(template) for template in self._complete)
        tx, ty, tw_roi, th_roi = self.hud_roi(DONE_TITLE_ROI)
        cx, cy, cw_roi, ch_roi = self.panel_roi(CONTINUE_BTN_ROI)
        if (
            frame.shape[0] < max(ty + th_roi, cy + ch_roi)
            or frame.shape[1] < max(tx + tw_roi, cx + cw_roi)
        ):
            return None

        title_bgr = frame[ty : ty + th_roi, tx : tx + tw_roi]
        title_gray = cv2.cvtColor(title_bgr, cv2.COLOR_BGR2GRAY)
        title_cc, tlx, tly = best_match(title_gray, done_title)
        if title_cc < DONE_TITLE_CC_THRESHOLD:
            return None
        tth, ttw = done_title.shape[:2]
        if self._verify_gold_banner_patch(
            title_bgr[tly : tly + tth, tlx : tlx + ttw],
            title_gray[tly : tly + tth, tlx : tlx + ttw],
        ) is None:
            return None

        cont_bgr = frame[cy : cy + ch_roi, cx : cx + cw_roi]
        cont_gray = cv2.cvtColor(cont_bgr, cv2.COLOR_BGR2GRAY)
        cont_cc, clx, cly = best_match(cont_gray, continue_btn)
        if cont_cc < CONTINUE_CC_THRESHOLD:
            return None
        cth, ctw = continue_btn.shape[:2]
        if self._verify_dark_pill_patch(
            cont_bgr[cly : cly + cth, clx : clx + ctw],
            cont_gray[cly : cly + cth, clx : clx + ctw],
        ) is None:
            return None

        abs_cx, abs_cy = cx + clx, cy + cly
        video_annotations.publish_frame_boxes(
            frame, ((tx + tlx, ty + tly, ttw, tth), (abs_cx, abs_cy, ctw, cth)),
            label=video_annotations.Label.COMPLETE, scores=(title_cc, cont_cc),
        )
        return TemplateHit(
            kind="complete",
            click_point=(int(abs_cx + ctw // 2), int(abs_cy + cth // 2)),
            primary_score=title_cc,
            secondary_score=cont_cc,
        )


class CraftingSkipController(CutsceneFollower):
    """Menu-gated crafting cutscene skipper and `继续制作` auto-clicker.

    - Stage 1 (`[Esc] 跳过 ⏭`) is ONLY allowed after the crafting detail screen
      (`确认制作`) has been observed within `craft_menu_arm_window`.
    - Stage 2 (`制作完成` + `继续制作`) clicks `继续制作` when both the golden
      completion banner and the `继续制作` button are visible, returning cleanly to
      the crafting list screen and disarming immediately once closed.

    ``phase`` is ``idle``, ``post_skip`` or ``complete_closing``."""

    def __init__(
        self,
        vision: CraftingVision,
        *,
        require_menu_gate: bool = True,
        craft_menu_arm_window: float = 10.0,
        post_skip_window: float = 8.0,
        complete_close_window: float = 4.0,
        skip_cooldown: float = 0.18,
        continue_cooldown: float = 0.40,
        max_continue_presses: int = 4,
    ):
        super().__init__(vision, require_menu_gate=require_menu_gate, menu_arm_window=craft_menu_arm_window,
                         post_skip_window=post_skip_window, skip_cooldown=skip_cooldown)
        self._vision = vision
        self.complete_close_window = complete_close_window
        self.continue_cooldown = continue_cooldown
        self.max_continue_presses = max_continue_presses

    def step(
        self,
        frame: Frame,
        now: float,
        *,
        tab_visible: bool = False,
        dialogue_active: bool = False,
    ) -> CutsceneStep:
        held_back = self._held_back(frame, now, tab_visible=tab_visible, dialogue_active=dialogue_active)
        if held_back is not None:
            return held_back

        # Crafting detail screen (`确认制作`) both arms Stage 1 entry and cleanly disarms any prior sequence.
        confirm = self._vision.detect_confirm_button(frame)
        if confirm is not None:
            return self._menu_seen(now, "craft_menu", confirm.primary_score, confirm.secondary_score)

        if self.active and now > self._armed_until:
            self._disarm_sequence()
            return CutsceneStep("none", "done")
        if not self.active and not self.is_menu_armed(now):
            return CutsceneStep("none", self.phase)

        # Stage 1: `[Esc] 跳过 ⏭` is strictly gated on prior crafting-detail observation (or active post_skip).
        closing = self.phase == "complete_closing"
        skip = None if closing else self._skip_step(frame)
        if skip is not None:
            return skip

        # Stage 2: `制作完成` + `继续制作` click (allowed after Stage 1 skip, or when menu-armed in case
        # the player pressed Esc manually or let the cutscene finish).
        complete = self._vision.detect_complete(frame)
        if complete is not None:
            if closing and self._presses >= self.max_continue_presses:
                return self._back_on_the_list()
            return CutsceneStep("click", "continue", click_point=complete.click_point, cooldown=self.continue_cooldown,
                                primary_score=complete.primary_score, secondary_score=complete.secondary_score)
        if closing and self._last_page_gone():
            return self._back_on_the_list()
        return CutsceneStep("none", self.phase)

    def _back_on_the_list(self) -> CutsceneStep:
        """Returned to the workbench list screen (`手工图桌 / 全部`): clear menu gate too so
        exiting the workbench never leaves a stale arming window for unrelated cutscenes."""
        self.reset()
        return CutsceneStep("none", "done")

    def on_acted(self, decision: CutsceneStep, now: float) -> None:
        if decision.action == "esc" and decision.kind == "skip":
            self._badge_pressed(now, "post_skip")
        elif decision.action == "click" and decision.kind == "continue":
            self._last_page_pressed(now, "complete_closing", self.complete_close_window)

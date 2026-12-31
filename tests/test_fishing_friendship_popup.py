"""Regression tests for the friendship confirmation that interrupts fishing."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from obsyc.agent.fishing_vision import (
    BLOCKING_DISMISS_POINT,
    FRIENDSHIP_PROMPT_ROI,
    FRIENDSHIP_TITLE_ROI,
    _has_friendship_completion_cue,
    dismiss_fishing_blocking_popup,
    has_fishing_social_popup,
)
from obsyc.agent.stamina import ToolIdlePolicy
from obsyc.agent.stamina.recovery import RecoveryGuard
from tests._fishing_fakes import FakeFoodVision, FakeRuntime


def _overlay() -> np.ndarray:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Two overlapping yellow shapes stand in for the paired stars in the report.
    for x in (610, 670):
        cv2.ellipse(frame, (x, 192), (36, 38), 0, 0, 360, (40, 214, 247), -1)
    return frame


class _Replay:
    stopped = False

    def __init__(self, popup, *, title="You're Now Friends!", footer="Click anywhere to close",
                 keep_visible=False):
        self.popup = popup
        self.title = title
        self.footer = footer
        self.keep_visible = keep_visible
        self.clicks = []
        self.log_messages = []
        self.closed = np.zeros_like(popup)

    def ocr(self, *, roi, frame):
        if frame is not self.popup:
            return []
        texts = {FRIENDSHIP_TITLE_ROI: self.title, FRIENDSHIP_PROMPT_ROI: self.footer}
        text = texts.get(roi, "")
        return [SimpleNamespace(text=text, box=(0, 0, 0, 0))] if text else []

    def click(self, x, y, *, post_delay=0.0, hold_alt=False):
        self.clicks.append((x, y, hold_alt))
        return True

    def capture(self):
        return self.popup if self.keep_visible or not self.clicks else self.closed

    def log(self, message, **kwargs):
        self.log_messages.append(message)


class FriendshipPopupTests(unittest.TestCase):
    def test_friendship_overlay_dismisses_and_confirms_the_next_frame(self):
        for title in ("You're Now Friends!", "You’re now friends!"):
            with self.subTest(title=title):
                runtime = _Replay(_overlay(), title=title)
                closed, newest = dismiss_fishing_blocking_popup(runtime, runtime.popup)
                self.assertTrue(closed)
                self.assertIs(newest, runtime.closed)
                self.assertEqual(runtime.clicks, [(*BLOCKING_DISMISS_POINT, False)])

    def test_close_footer_alone_and_title_without_close_footer_do_not_click(self):
        for title, footer in (("Friend request", "Click anywhere to close"),
                              ("You're Now Friends!", "Invite to Follow")):
            with self.subTest(title=title, footer=footer):
                runtime = _Replay(_overlay(), title=title, footer=footer)
                closed, _ = dismiss_fishing_blocking_popup(runtime, runtime.popup)
                self.assertFalse(closed)
                self.assertEqual(runtime.clicks, [])

    def test_same_screen_after_two_attempts_stays_blocked(self):
        runtime = _Replay(_overlay(), keep_visible=True)
        closed, newest = dismiss_fishing_blocking_popup(runtime, runtime.popup)
        self.assertFalse(closed)
        self.assertIs(newest, runtime.popup)
        self.assertEqual(runtime.clicks, [(*BLOCKING_DISMISS_POINT, False),
                                          (*BLOCKING_DISMISS_POINT, True)])

    def test_pond_bank_does_not_block_pre_eat(self):
        guard = RecoveryGuard(FakeRuntime(), FakeFoodVision(), ToolIdlePolicy(is_idle=lambda _: True))
        # #845: gold bank over dark water, with an uneven lower edge in both timeout frames.
        for height, edge_width in ((52, 8), (55, 7)):
            with self.subTest(height=height):
                frame = np.full((720, 1280, 3), (75, 116, 45), dtype=np.uint8)
                frame[120:166, 566:643] = (78, 173, 228)
                frame[166:120 + height, 566:566 + edge_width] = (78, 173, 228)
                self.assertFalse(_has_friendship_completion_cue(frame))
                self.assertTrue(guard.ready(frame))

    def test_side_bank_short_of_center_does_not_block_eating(self):
        guard = RecoveryGuard(FakeRuntime(), FakeFoodVision(), ToolIdlePolicy(is_idle=lambda _: True))
        frame = np.full((720, 1280, 3), (75, 116, 45), dtype=np.uint8)
        bank = np.array([[530, 154], [622, 154], [590, 198], [530, 187]])
        cv2.fillConvexPoly(frame, bank, (78, 173, 228))
        for view in (frame, cv2.flip(frame, 1)):
            self.assertFalse(_has_friendship_completion_cue(view))
            self.assertTrue(guard.ready(view))

    def test_clipped_banks_at_star_band_corners_do_not_block_eating(self):
        guard = RecoveryGuard(FakeRuntime(), FakeFoodVision(), ToolIdlePolicy(is_idle=lambda _: True))
        for top in (120, 203):
            with self.subTest(top=top):
                frame = np.full((720, 1280, 3), (75, 116, 45), dtype=np.uint8)
                # Sloping banks clipped at the upper/lower left of the star search area.
                bank = np.array([[530, top], [560, top], [626, top + 52], [530, top + 52]])
                cv2.fillConvexPoly(frame, bank, (78, 173, 228))
                self.assertTrue(guard.ready(frame))

    def test_off_center_gold_cut_by_vertical_boundary_is_not_a_friendship_popup(self):
        # #1756: sunlit scenery in the bottom right of the star band. Its hue,
        # area, size and dim surround all pass the original star checks.
        frame = np.full((720, 1280, 3), (58, 121, 52), dtype=np.uint8)
        patch = np.array([[640, 185], [661, 172], [718, 211], [671, 268], [629, 255]])
        cv2.fillConvexPoly(frame, patch, (70, 210, 245))
        for view in (frame, cv2.flip(frame, 1)):
            self.assertFalse(_has_friendship_completion_cue(view))
        # A thin connected strip may extend the bounding box across the center.
        frame[252:256, 602:645] = (70, 210, 245)
        self.assertFalse(_has_friendship_completion_cue(frame))
        # A centered pair can still be clipped during the entrance animation.
        self.assertTrue(_has_friendship_completion_cue(np.roll(_overlay(), 32, axis=0)))

    def test_dense_patch_does_not_hide_a_separate_friendship_cue(self):
        frame = np.roll(_overlay(), 18, axis=0)  # Leave a gap between the stars and the patch.
        frame[120:160, 670:742] = (78, 173, 228)
        guard = RecoveryGuard(FakeRuntime(), FakeFoodVision(), ToolIdlePolicy(is_idle=lambda _: True))
        self.assertTrue(_has_friendship_completion_cue(frame))
        self.assertFalse(guard.ready(frame))

    def test_sunlit_grass_does_not_trigger_friendship_cue(self):
        self.assertTrue(_has_friendship_completion_cue(_overlay()))
        self.assertTrue(has_fishing_social_popup(_overlay()))

        # Morning sunlit yellow-green grass (HSV ~ 42, 132, 202) in the top-center star band
        # must not trigger the friendship completion pre-check (Issue #164).
        grass_bgr = cv2.cvtColor(np.array([[[42, 132, 202]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        grass = np.full((720, 1280, 3), (120, 145, 70), dtype=np.uint8)
        grass[135:245, 580:700] = grass_bgr
        self.assertFalse(_has_friendship_completion_cue(grass))
        self.assertFalse(has_fishing_social_popup(grass))

        # Bright sunlit backdrop around a gold patch is not a dimmed modal overlay.
        bright_bg = np.full((720, 1280, 3), (185, 205, 175), dtype=np.uint8)
        for x in (610, 670):
            cv2.ellipse(bright_bg, (x, 192), (36, 38), 0, 0, 360, (40, 214, 247), -1)
        self.assertFalse(_has_friendship_completion_cue(bright_bg))

    def test_centered_sunlit_dirt_cliff_wall_does_not_block_pre_eat(self):
        # Centered L-shaped orange-brown pond cliff wall (HSV ~ 19, 176, 198..228) over shadowed
        # green water (V ~ 121): does not touch ROI edges and has fill ~ 0.53, yet must not
        # masquerade as the bright golden friendship stars (HSV ~ 25, 214, 247).
        guard = RecoveryGuard(FakeRuntime(), FakeFoodVision(), ToolIdlePolicy(is_idle=lambda _: True))
        for hsv_color in ((19, 176, 198), (19, 168, 228), (20, 175, 205), (22, 175, 198)):
            with self.subTest(hsv_color=hsv_color):
                frame = np.full((720, 1280, 3), (58, 121, 52), dtype=np.uint8)
                cliff_bgr = tuple(
                    int(v)
                    for v in cv2.cvtColor(np.array([[hsv_color]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
                )
                cliff = np.array([[589, 181], [662, 181], [662, 205], [615, 205], [615, 238], [589, 238]])
                cv2.fillPoly(frame, [cliff], cliff_bgr)
                self.assertFalse(_has_friendship_completion_cue(frame))
                self.assertTrue(guard.ready(frame))

        # Genuine warm golden-yellow stars (HSV = 23, 200, 230) on a dimmed modal still match.
        warm_stars = np.zeros((720, 1280, 3), dtype=np.uint8)
        star_bgr = tuple(
            int(v)
            for v in cv2.cvtColor(np.array([[[23, 200, 230]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        )
        for x in (610, 670):
            cv2.ellipse(warm_stars, (x, 192), (36, 38), 0, 0, 360, star_bgr, -1)
        self.assertTrue(_has_friendship_completion_cue(warm_stars))
        self.assertFalse(guard.ready(warm_stars))
